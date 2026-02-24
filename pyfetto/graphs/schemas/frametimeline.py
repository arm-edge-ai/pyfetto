# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import pandera as pa
from pandera.typing import Series


class FrameTimelineSchema(pa.DataFrameModel):
    """Schema for frame timeline data.

    Required by: frame timeline graph functions
    Producers: pyfetto.perfetto_parser.frametimeline
    """

    process_name: Series[str] = pa.Field(description="Process name")
    jank_type: Series[str] = pa.Field(description="Jank classification type")
    frame_count: Series[int] = pa.Field(ge=0, description="Number of frames")

    class Config:
        strict = True
        coerce = True
