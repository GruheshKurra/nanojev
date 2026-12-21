"""Control for the policy diagnostic: same pipeline and questions, but the policy states the outcome outright.
Run in place of finetune.py, with the same flags."""
import json, random, runpy, sys
sys.path.insert(0, ".")
import policytrain
from nanojev.format import state_to_text
make = policytrain.build
def build(trained, split, groups=None):
    items = make(trained, split, groups)
    rng = random.Random(split)
    pick = {}
    for i in items:
        spec = policytrain.DOMAINS[i["q"].family]
        auto, human = pick.setdefault(i["group"], (rng.choice(spec["auto"]), rng.choice(spec["human"])))
        state = json.loads(i["q"].state)
        state["policy"] = policytrain.cap(auto if i["auto"] else human) + "."
        i["q"].state = state_to_text(state)
    return items
policytrain.build = build
runpy.run_path("finetune.py", run_name="__main__")
