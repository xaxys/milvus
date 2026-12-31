// Licensed to the LF AI & Data foundation under one or more contributor
// license agreements. See the NOTICE file distributed with this work for
// additional information regarding copyright ownership. The ASF licenses this
// file to you under the Apache License, Version 2.0 (the "License"); you may not
// use this file except in compliance with the License. You may obtain a copy of
// the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
// WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
// License for the specific language governing permissions and limitations
// under the License.

package importutilv2

// Derived Import V3 execution inputs. Both derivations are pure functions of the
// frozen collection schema (plus the backup flag), so DataCoord (slot sizing,
// sort-compaction planning) and the DataNode (reshard / import execution, sort
// compaction) compute them from the same helper instead of carrying a copy in a
// task plan, which would be a second source of truth.

import (
	"math"
	"slices"
	"strconv"

	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// SortFieldIDs returns the storage order shared by compaction and Import V3:
// [primary key].
func SortFieldIDs(schema *schemapb.CollectionSchema) ([]int64, error) {
	pk, err := typeutil.GetPrimaryFieldSchema(schema)
	if err != nil {
		return nil, err
	}
	return []int64{pk.GetFieldID()}, nil
}

// FinalFragmentSchema normalizes fragment column types (such as TEXT -> VarChar)
// without appending RowID or system fields, for final PK-only/projected fragments.
func FinalFragmentSchema(schema *schemapb.CollectionSchema) *schemapb.CollectionSchema {
	cloned := proto.Clone(schema).(*schemapb.CollectionSchema)
	// Fragments and intermediates store TEXT as raw UTF-8, not manifest LOB
	// references, so TEXT is mapped to VarChar for the ordinary storage
	// sort/merge/writer paths. The max_length is a placeholder that nothing on
	// this path reads: TEXT has no length limit by design (insert skips the
	// check for TEXT), and the fragment sort/merge/writer never consults
	// max_length, so any value works. A sentinel avoids ever rejecting a valid
	// TEXT value if a later change starts validating max_length.
	for _, field := range cloned.GetFields() {
		if field.GetDataType() == schemapb.DataType_Text {
			field.DataType = schemapb.DataType_VarChar
			field.TypeParams = append(field.TypeParams, &commonpb.KeyValuePair{
				Key:   common.MaxLengthKey,
				Value: strconv.FormatInt(math.MaxInt64, 10),
			})
		}
	}
	return cloned
}

// FragmentSchema returns the schema of the fields physically present in Import
// V3 fragments and merge intermediates. Ordinary fragments carry the user fields
// plus a materialized RowID (Reshard computes it) and every function output
// column; backup fragments retain their source-provided function outputs, so
// they use the full system field schema.
//
// It is derived from the frozen collection schema, on the DataNode at dispatch
// and on the DataCoord for slot sizing, rather than frozen into the task plan.
func FragmentSchema(schema *schemapb.CollectionSchema, backup bool) *schemapb.CollectionSchema {
	cloned := FinalFragmentSchema(schema)
	if backup {
		return typeutil.AppendSystemFields(cloned)
	}
	cloned.Fields = append(cloned.Fields, &schemapb.FieldSchema{
		FieldID: common.RowIDField, Name: common.RowIDFieldName, DataType: schemapb.DataType_Int64,
	})
	return cloned
}

// ProjectSchemaFields derives a projected schema containing only fieldIDs in
// requested order (returning schema unchanged when fieldIDs is empty). Primary
// keys have AutoID cleared so format readers require explicit PK values, and
// collection properties (timezone, CMEK cipher keys) are preserved.
func ProjectSchemaFields(schema *schemapb.CollectionSchema, fieldIDs []int64) (*schemapb.CollectionSchema, error) {
	if len(fieldIDs) == 0 {
		return schema, nil
	}
	byID := make(map[int64]*schemapb.FieldSchema, len(schema.GetFields()))
	for _, f := range schema.GetFields() {
		byID[f.GetFieldID()] = f
	}
	selected := typeutil.NewUniqueSet()
	fields := make([]*schemapb.FieldSchema, 0, len(fieldIDs))
	enableDynamic := false
	for _, id := range fieldIDs {
		if selected.Contain(id) {
			continue
		}
		src, ok := byID[id]
		if !ok {
			return nil, merr.WrapErrImportSysFailedMsg("projected field %d not found in schema", id)
		}
		selected.Insert(id)
		f := proto.Clone(src).(*schemapb.FieldSchema)
		if f.GetIsPrimaryKey() {
			f.AutoID = false
		}
		if f.GetIsDynamic() {
			enableDynamic = true
		}
		fields = append(fields, f)
	}
	if len(fields) == 1 && fields[0].GetIsPrimaryKey() {
		fields[0].IsPartitionKey = false
		fields[0].IsClusteringKey = false
	}
	var functions []*schemapb.FunctionSchema
	for _, fn := range schema.GetFunctions() {
		keep := true
		for _, id := range fn.GetInputFieldIds() {
			keep = keep && selected.Contain(id)
		}
		for _, id := range fn.GetOutputFieldIds() {
			keep = keep && selected.Contain(id)
		}
		if keep {
			functions = append(functions, proto.Clone(fn).(*schemapb.FunctionSchema))
		}
	}
	var structArrayFields []*schemapb.StructArrayFieldSchema
	for _, sf := range schema.GetStructArrayFields() {
		if selected.Contain(sf.GetFieldID()) {
			structArrayFields = append(structArrayFields, proto.Clone(sf).(*schemapb.StructArrayFieldSchema))
		}
	}
	return &schemapb.CollectionSchema{
		Name:               schema.GetName(),
		Description:        schema.GetDescription(),
		AutoID:             false,
		Fields:             fields,
		StructArrayFields:  structArrayFields,
		Functions:          functions,
		EnableDynamicField: enableDynamic,
		Properties:         slices.Clone(schema.GetProperties()),
		DbName:             schema.GetDbName(),
		Version:            schema.GetVersion(),
	}, nil
}

// DeletePKOnlySchema derives a temporary single-column schema containing only
// the explicit primary key field for delete-mode readers and fragment writers.
func DeletePKOnlySchema(schema *schemapb.CollectionSchema) (*schemapb.CollectionSchema, error) {
	pkField, err := typeutil.GetPrimaryFieldSchema(schema)
	if err != nil {
		return nil, err
	}
	return ProjectSchemaFields(schema, []int64{pkField.GetFieldID()})
}

// UpsertExplicitPKSchema clones schema with AutoID cleared on the primary-key
// field so every format reader (CSV, JSON, Parquet, NumPy) requires an explicit
// PK value on each row while preallocated ID ranges still populate RowID.
func UpsertExplicitPKSchema(schema *schemapb.CollectionSchema) (*schemapb.CollectionSchema, error) {
	if _, err := typeutil.GetPrimaryFieldSchema(schema); err != nil {
		return nil, err
	}
	cloned := proto.Clone(schema).(*schemapb.CollectionSchema)
	cloned.AutoID = false
	for _, field := range cloned.GetFields() {
		if field.GetIsPrimaryKey() {
			field.AutoID = false
			break
		}
	}
	return cloned, nil
}

// SourceReadSchema returns the schema used to read and normalize source files
// for the given write_mode.
func SourceReadSchema(schema *schemapb.CollectionSchema, mode internalpb.WriteMode) (*schemapb.CollectionSchema, error) {
	switch mode {
	case internalpb.WriteMode_WRITE_MODE_DELETE:
		return DeletePKOnlySchema(schema)
	case internalpb.WriteMode_WRITE_MODE_UPSERT:
		return UpsertExplicitPKSchema(schema)
	default:
		return schema, nil
	}
}
