# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import pandera as pa


class StrictSchema(pa.DataFrameModel):
    """Base schema with strict validation and type coercion."""

    class Config:
        strict = True
        coerce = True
