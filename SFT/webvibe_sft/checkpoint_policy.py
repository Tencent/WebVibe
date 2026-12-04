"""Keep complete training checkpoints even when an older launcher requests pruning."""

from functools import wraps


def enforce(args):
    args.save_only_model = False
    args.save_total_limit = None
    training_args = getattr(args, "training_args", None)
    if training_args is not None:
        training_args.save_only_model = False
        training_args.save_total_limit = None


def install_on(module):
    arguments = module.SftArguments
    if getattr(arguments, "_webvibe_checkpoint_policy", False):
        return
    original = arguments.__post_init__

    @wraps(original)
    def post_init(self):
        original(self)
        enforce(self)

    arguments.__post_init__ = post_init
    arguments._webvibe_checkpoint_policy = True
