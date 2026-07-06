from .baselines import TemporalClassifierBaseline
from .peta_net import AWMJEHNet


def build_model(config):
    model_name = config['model'].get('name', 'AWM-JEH').lower()
    model_name = model_name.replace('_', '-')

    if model_name in {'awm-jeh', 'awmjeh', 'peta-net', 'petanet'}:
        return AWMJEHNet(config)
    if model_name in {'temporal-classifier', 'temporal-classifier-baseline'}:
        return TemporalClassifierBaseline(config)

    raise ValueError(f"Unsupported model name: {config['model'].get('name')}")
