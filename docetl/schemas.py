from . import dataset
from .base_schemas import (
    ParsingTool,
    PipelineOutput,
    PipelineSpec,
    PipelineStep,
)
from .operations import (
    add_uuid,
    cluster,
    code_operations,
    decide,
    equijoin,
    extract,
    filter,
    gather,
    link_resolve,
    map,
    rank,
    reduce,
    resolve,
    sample,
    scan,
    split,
    topk,
    unnest,
    unnest_columns,
    web_fetch,
    web_search,
)

AddUuidOp = add_uuid.AddUuidOperation.schema
ClusterOp = cluster.ClusterOperation.schema
CodeFilterOp = code_operations.CodeFilterOperation.schema
CodeMapOp = code_operations.CodeMapOperation.schema
CodeReduceOp = code_operations.CodeReduceOperation.schema
DecideOp = decide.DecideOperation.schema
EquijoinOp = equijoin.EquijoinOperation.schema
ExtractOp = extract.ExtractOperation.schema
FilterOp = filter.FilterOperation.schema
GatherOp = gather.GatherOperation.schema
LinkResolveOp = link_resolve.LinkResolveOperation.schema
MapOp = map.MapOperation.schema
ParallelMapOp = map.ParallelMapOperation.schema
RankOp = rank.RankOperation.schema
ReduceOp = reduce.ReduceOperation.schema
ResolveOp = resolve.ResolveOperation.schema
SampleOp = sample.SampleOperation.schema
ScanOp = scan.ScanOperation.schema
SplitOp = split.SplitOperation.schema
TopKOp = topk.TopKOperation.schema
UnnestColumnsOp = unnest_columns.UnnestColumnsOperation.schema
UnnestOp = unnest.UnnestOperation.schema
WebFetchOp = web_fetch.WebFetchOperation.schema
WebSearchOp = web_search.WebSearchOperation.schema

OpType = (
    AddUuidOp
    | ClusterOp
    | CodeFilterOp
    | CodeMapOp
    | CodeReduceOp
    | DecideOp
    | EquijoinOp
    | ExtractOp
    | FilterOp
    | GatherOp
    | LinkResolveOp
    | MapOp
    | ParallelMapOp
    | RankOp
    | ReduceOp
    | ResolveOp
    | SampleOp
    | ScanOp
    | SplitOp
    | TopKOp
    | UnnestColumnsOp
    | UnnestOp
    | WebFetchOp
    | WebSearchOp
)

Dataset = dataset.DataLoader.schema

__all__ = [
    "AddUuidOp",
    "ClusterOp",
    "CodeFilterOp",
    "CodeMapOp",
    "CodeReduceOp",
    "Dataset",
    "DecideOp",
    "EquijoinOp",
    "ExtractOp",
    "FilterOp",
    "GatherOp",
    "LinkResolveOp",
    "MapOp",
    "OpType",
    "ParallelMapOp",
    "ParsingTool",
    "PipelineOutput",
    "PipelineSpec",
    "PipelineStep",
    "RankOp",
    "ReduceOp",
    "ResolveOp",
    "SampleOp",
    "ScanOp",
    "SplitOp",
    "TopKOp",
    "UnnestColumnsOp",
    "UnnestOp",
    "WebFetchOp",
    "WebSearchOp",
]
