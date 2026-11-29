"""Post-training techniques for LLM alignment and improvement."""

from rung.sim.techniques.base_technique import BaseTechnique, TechniqueConfig
from rung.sim.techniques.dpo import DPO, DPOConfig
from rung.sim.techniques.grpo import GRPO, GRPOConfig
from rung.sim.techniques.ipo import IPO, IPOConfig
from rung.sim.techniques.kto import KTO, KTOConfig
from rung.sim.techniques.orpo import ORPO, ORPOConfig
from rung.sim.techniques.ppo import PPO, PPOConfig
from rung.sim.techniques.rlaif import RLAIF, RLAIFConfig
from rung.sim.techniques.rlhf import RLHF, RLHFConfig
from rung.sim.techniques.simpo import SimPO, SimPOConfig
from rung.sim.techniques.spin import SPIN, SPINConfig
from rung.sim.techniques.spo import SPO, SPOConfig

TECHNIQUE_REGISTRY: dict[str, type[BaseTechnique]] = {
    "ppo": PPO,
    "grpo": GRPO,
    "spo": SPO,
    "dpo": DPO,
    "kto": KTO,
    "orpo": ORPO,
    "rlhf": RLHF,
    "rlaif": RLAIF,
    "spin": SPIN,
    "simpo": SimPO,
    "ipo": IPO,
}

# Priority groupings for details-on-demand display
PRIORITY_1 = ["ppo", "grpo", "dpo", "spo", "rlhf"]  # Most important, show first
PRIORITY_2 = ["kto", "orpo", "rlaif", "spin", "simpo"]  # Advanced
PRIORITY_3 = ["ipo"]  # Experimental

__all__ = [
    "DPO",
    "GRPO",
    "IPO",
    "KTO",
    "ORPO",
    "PPO",
    "PRIORITY_1",
    "PRIORITY_2",
    "PRIORITY_3",
    "RLAIF",
    "RLHF",
    "SPIN",
    "SPO",
    "TECHNIQUE_REGISTRY",
    "BaseTechnique",
    "DPOConfig",
    "GRPOConfig",
    "IPOConfig",
    "KTOConfig",
    "ORPOConfig",
    "PPOConfig",
    "RLAIFConfig",
    "RLHFConfig",
    "SPINConfig",
    "SPOConfig",
    "SimPO",
    "SimPOConfig",
    "TechniqueConfig",
]
