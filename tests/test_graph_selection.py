"""Keep synthetic graph contracts separate from the opt-in PNG gallery."""

import inspect

from tests import test_graphs as graph_tests


def test_only_graph_gallery_requires_visual_opt_in() -> None:
    module_marks = getattr(graph_tests, "pytestmark", [])
    if not isinstance(module_marks, (list, tuple)):
        module_marks = [module_marks]
    assert all(mark.name != "visual" for mark in module_marks)

    gallery_selection = set()
    for name, function in inspect.getmembers(graph_tests, inspect.isfunction):
        if not name.startswith("test_"):
            continue
        is_gallery = "graph_output_dir" in inspect.signature(function).parameters
        marker_names = {mark.name for mark in getattr(function, "pytestmark", [])}
        assert ("visual" in marker_names) == is_gallery, name
        gallery_selection.add(is_gallery)
    assert gallery_selection == {False, True}
