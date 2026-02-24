# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import pandera as pa
from pandera.typing import Series


class PowerRailsSchema(pa.DataFrameModel):
    """Schema for power rails data.

    Required by: pyfetto.graphs.create_power_rails_graph()
    Producers: pyfetto.perfetto_parser.complex (Android), perfetto_parser.wattson
    """

    component: Series[str] = pa.Field(description="Power rail component name")
    power: Series[float] = pa.Field(ge=0, description="Power consumption")
    energy: Series[float] = pa.Field(ge=0, description="Energy consumption")

    class Config:
        strict = True
        coerce = True
