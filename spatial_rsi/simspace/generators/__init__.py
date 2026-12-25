from spatial_rsi.schema import Capability
from spatial_rsi.simspace.generators import direction

GENERATORS = {Capability.DIRECTION_AND_RELATIVE_POSITION: direction.generate}
