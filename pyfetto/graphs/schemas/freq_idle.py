# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import pandera as pa
from pandera.typing import Series


class FreqIdleSchema(pa.DataFrameModel):
    """Schema for CPU frequency and idle state data.

    Required by: pyfetto.graphs.create_freq_and_idle_graph()
    Producers: pyfetto.perfetto_parser.complex
    """

    cpu: Series[int] = pa.Field(ge=0, description="CPU core index")
    cluster: Series[str] = pa.Field(description="Cluster name (e.g. 'little', 'big')")
    frequency_mhz: Series[float] = pa.Field(ge=0, description="CPU frequency in MHz")
    idle_pct: Series[float] = pa.Field(ge=0, le=100, description="Idle percentage")
    duration_ms: Series[float] = pa.Field(ge=0, description="Duration in milliseconds")

    class Config:
        strict = True
        coerce = True
