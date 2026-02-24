# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import pandera as pa
from pandera.typing import Series


class ThreadSummarySchema(pa.DataFrameModel):
    """Schema for thread summary data.

    Required by: pyfetto.graphs.create_thread_summary_graph()
    Producers: pyfetto.perfetto_parser.complex
    """

    thread_name: Series[str] = pa.Field(description="Thread name")
    process_name: Series[str] = pa.Field(description="Process name")
    runtime_ms: Series[float] = pa.Field(ge=0, description="Runtime in milliseconds")

    class Config:
        strict = True
        coerce = True
