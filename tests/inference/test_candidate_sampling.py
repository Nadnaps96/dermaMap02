from __future__ import annotations

import pytest

from dermamap_acnefusion.inference.preprocessing import (
    PreprocessingMetadata,
    TileTransform,
    source_point_to_most_centered_tile,
)


def _metadata(
    boxes: tuple[tuple[int, tuple[float, float, float, float]], ...],
) -> PreprocessingMetadata:
    return PreprocessingMetadata(
        source_width_px=100,
        source_height_px=100,
        working_width_px=100,
        working_height_px=100,
        working_scale=1.0,
        global_content_box_px=(0, 0, 64, 64),
        tiles=tuple(
            TileTransform(
                tile_index=index,
                x_px=0,
                y_px=0,
                side_px=64,
                source_box_normalized=box,
            )
            for index, box in boxes
        ),
    )


def test_overlap_point_uses_tile_where_it_is_most_centered() -> None:
    metadata = _metadata(
        (
            (0, (0.0, 0.0, 0.6, 1.0)),
            (1, (0.4, 0.0, 1.0, 1.0)),
        )
    )

    tile_index, local_xy = source_point_to_most_centered_tile(
        metadata,
        source_xy_normalized=(0.55, 0.5),
    )

    assert tile_index == 1
    assert local_xy == pytest.approx((0.25, 0.5))


def test_non_overlap_point_has_one_exact_mapping() -> None:
    metadata = _metadata(
        (
            (0, (0.0, 0.0, 0.5, 1.0)),
            (1, (0.5, 0.0, 1.0, 1.0)),
        )
    )

    tile_index, local_xy = source_point_to_most_centered_tile(
        metadata,
        source_xy_normalized=(0.2, 0.4),
    )

    assert tile_index == 0
    assert local_xy == pytest.approx((0.4, 0.4))


def test_exact_centrality_tie_uses_lowest_stable_tile_index() -> None:
    metadata = _metadata(
        (
            (7, (0.0, 0.0, 1.0, 1.0)),
            (3, (0.0, 0.0, 1.0, 1.0)),
        )
    )

    tile_index, local_xy = source_point_to_most_centered_tile(
        metadata,
        source_xy_normalized=(0.5, 0.5),
    )

    assert tile_index == 3
    assert local_xy == (0.5, 0.5)


@pytest.mark.parametrize(
    "source_xy",
    ((-0.01, 0.5), (0.5, 1.01), (float("nan"), 0.5)),
)
def test_invalid_source_point_fails_closed(source_xy: tuple[float, float]) -> None:
    metadata = _metadata(((0, (0.0, 0.0, 1.0, 1.0)),))

    with pytest.raises(ValueError, match="finite normalized coordinates"):
        source_point_to_most_centered_tile(
            metadata,
            source_xy_normalized=source_xy,
        )
