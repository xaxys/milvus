// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package importv3

import (
	"context"

	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexcgopb"
	"github.com/milvus-io/milvus/pkg/v3/taskcommon"
)

// reduceTask executes one ReduceTask run: streaming range-partitioned SST merge
// over ChunkManager.ReadAt, checking/deduplicating primary keys and optionally
// materializing one bounded StorageV3 L0 delta segment.
type reduceTask struct {
	workerTaskBase
	req           *datapb.ReduceTaskRequest
	cm            storage.ChunkManager
	pluginContext *indexcgopb.StoragePluginContext
}

// NewReduceTask builds one ReduceTask run for the import V3 scheduler.
func NewReduceTask(req *datapb.ReduceTaskRequest, cm storage.ChunkManager, pluginContext *indexcgopb.StoragePluginContext, resource taskcommon.Resource) Task {
	return &reduceTask{
		workerTaskBase: workerTaskBase{
			taskID:   req.GetTaskId(),
			runID:    req.GetRunId(),
			slot:     req.GetSlot(),
			resource: resource,
		},
		req:           req,
		cm:            cm,
		pluginContext: pluginContext,
	}
}

func (t *reduceTask) Kind() string { return "reduce" }

func (t *reduceTask) Execute(ctx context.Context) (any, error) {
	return executeReducePlan(ctx, t.cm, t.req, t.req.GetPlan(), t.pluginContext, t.resource.Memory)
}
