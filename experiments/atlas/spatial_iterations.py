"""Mesh sensitivity to the optimizer cap. All other settings match spatial_mesh."""
from functools import partial

from direction_mesh import main
from spatial_mesh import prepare


if __name__=='__main__':
    main(partial(prepare,iterations=1600))
