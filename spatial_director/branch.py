"""SpatialDirector Branch: a lazy switch whose inputs name themselves after the connected nodes.

An independent counterpart of the stock ComfyUI Branch node; the stock node is neither patched nor used.
The naming lives in web/spatial_director_branch.js. The frontend sends `input_names`, a JSON list whose
position is the input number, so a gap between connected inputs can never select the wrong one.
"""

import json

from comfy_api.latest import io

GROUP = "autogrow"
PREFIX = "branch"
MAX_BRANCHES = 32


def selected_key(branch, input_names, autogrow):
    """Return the autogrow key of the input called `branch`."""
    try:
        names = json.loads(input_names or "[]")
    except (TypeError, ValueError):
        names = []
    if not isinstance(names, list):
        names = []
    # Without the frontend script (API use) the plain names branch0, branch1, ... still work.
    key = f"{PREFIX}{names.index(branch)}" if branch and branch in names else branch
    if key in (autogrow or {}):
        return key
    available = ", ".join(name for name in names if name) or ", ".join(autogrow or {}) or "-"
    raise ValueError(f"Вход «{branch}» не подключён. Выберите в поле branch один из: {available}. "
                     f"(Input '{branch}' is not connected.)")


class SpatialDirectorBranch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        match = io.MatchType.Template("switch")
        template = io.Autogrow.TemplatePrefix(
            input=io.MatchType.Input(PREFIX, template=match, lazy=True, optional=True),
            prefix=PREFIX, min=1, max=MAX_BRANCHES)
        return io.Schema(
            node_id="SpatialDirectorBranch",
            display_name="SpatialDirector Branch (Auto Names)",
            category="SpatialDirector",
            description="Passes one of the connected inputs on; only the selected one is executed. "
                        "Every input takes the title of the node connected to it. "
                        "Double click an input to give it your own name.",
            search_aliases=["branch", "switch", "choice", "pick"],
            inputs=[
                io.Autogrow.Input(GROUP, template=template),
                io.String.Input("branch", extra_dict={"widgetType": "SPATIALDIRECTOR_BRANCH_SELECTOR"}),
                io.String.Input("input_names", default="[]", optional=True, socketless=True,
                                extra_dict={"widgetType": "SPATIALDIRECTOR_BRANCH_NAMES"}),
            ],
            outputs=[io.MatchType.Output(template=match, display_name="output")],
        )

    @classmethod
    def check_lazy_status(cls, branch, autogrow=None, input_names="[]"):
        return [f"{GROUP}.{selected_key(branch, input_names, autogrow)}"]

    @classmethod
    def execute(cls, branch, autogrow=None, input_names="[]") -> io.NodeOutput:
        return io.NodeOutput(autogrow[selected_key(branch, input_names, autogrow)])
