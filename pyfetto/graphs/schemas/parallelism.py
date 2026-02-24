# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import pandera as pa
from pandera.typing import Series


class ClusterParallelismSchema(pa.DataFrameModel):
    """Schema for cluster parallelism data.

    Required by: pyfetto.graphs.create_cluster_parallelism_graph()
    Producers: pyfetto.perfetto_parser.complex
    """

    cluster: Series[str] = pa.Field(description="Cluster name")
    parallelism: Series[int] = pa.Field(ge=0, description="Number of active cores")
    duration_ms: Series[float] = pa.Field(ge=0, description="Duration in milliseconds")

    class Config:
        strict = True
        coerce = True
