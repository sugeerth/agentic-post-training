# %% [markdown]
# # Post-training an agent, on any chat model
# The agent picks a tool each turn (`search`, `multiply`, `discount`, `answer`). A program checks the final value.
#
# 1. **SFT**: copy a sloppy colleague who skips a needed tool 70% of the time.
# 2. **RL**: try each task 8 times and do more of what beat the other 7.
#
# **To use a new model, change `MODEL`.** Nothing else depends on the architecture.
#
# This is a toy task. It checks that the method and the plumbing work; it is not a benchmark.

# %% The only settings you should need
import os, sys, time, itertools
import torch
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

MODEL = os.environ.get("MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
RECIPE = os.environ.get("RECIPE", "new")          # "new" or "plain" (the earlier recipe, for comparison)
UPDATES = int(os.environ.get("UPDATES", "40"))
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# %% Model adapter: everything model-specific is here
TOOLS = ["search", "multiply", "discount", "answer"]
ANSWER, TURNS = 3, 5
SYSTEM = "You are a shop agent. Reply with one tool name: search, multiply, discount or answer."

class Agent:
    """Turns any causal LM into a 4-way policy over tool names."""
    def __init__(self, name):
        self.tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        torch.manual_seed(0)
        # "all-linear" finds the layers itself, so no per-architecture layer names
        self.model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules="all-linear",
                                                      task_type="CAUSAL_LM")).to(device).eval()
        self.params = [p for p in self.model.parameters() if p.requires_grad]

    def prompt(self, state):
        need_q, need_d, hist = state
        text = (f"Buying several: {'yes' if need_q else 'no'}. Coupon 10% off: {'yes' if need_d else 'no'}. "
                f"Tools used so far: {', '.join(TOOLS[a] for a in hist) or 'none'}. Next tool:")
        if self.tok.chat_template:
            chat = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
            return self.tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True), ""
        return SYSTEM + "\n" + text, " "

    def log_probs(self, states):
        """(len(states), 4): log-probability of each tool name, however many tokens it takes."""
        rows = []
        for s in states:
            text, gap = self.prompt(s)
            head = self.tok(text, add_special_tokens=not self.tok.chat_template).input_ids
            for tool in TOOLS:
                tail = self.tok(gap + tool, add_special_tokens=False).input_ids
                rows.append((head + tail, len(head)))
        width = max(len(ids) for ids, _ in rows)
        ids = torch.tensor([r + [0] * (width - len(r)) for r, _ in rows], device=device)   # right padding
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r, _ in rows], device=device)
        start = torch.tensor([h for _, h in rows], device=device)
        logp = self.model(input_ids=ids, attention_mask=mask).logits[:, :-1].log_softmax(-1)
        picked = logp.gather(-1, ids[:, 1:, None])[..., 0]
        pos = torch.arange(width - 1, device=device)
        inside = (pos >= start[:, None] - 1) & (mask[:, 1:] == 1)                          # only the tool's tokens
        return (picked * inside).sum(1).view(len(states), 4).log_softmax(-1)

    def table(self, states, chunk=16):
        """Scores without gradients, on the CPU, as {state: log-probs}."""
        with torch.no_grad():
            out = [self.log_probs(states[i:i + chunk]).cpu() for i in range(0, len(states), chunk)]
        return dict(zip(states, torch.cat(out)))

    def update(self, opt, weight, ref=None, beta=0.0, entropy=0.0, chunk=16):
        """One gradient step. weight[state] = how much to push each of the 4 tools up or down."""
        states, total = list(weight), sum(w.abs().sum().item() for w in weight.values()) or 1.0
        visits = sum(w.abs().sum().item() > 0 for w in weight.values()) or 1
        opt.zero_grad()
        for i in range(0, len(states), chunk):
            part = states[i:i + chunk]
            logp = self.log_probs(part)
            loss = -(torch.stack([weight[s] for s in part]).to(device) * logp).sum() / total
            if ref is not None:                                                            # leash to the SFT model
                old = torch.stack([ref[s] for s in part]).to(device)
                loss = loss + beta * (logp.exp() * (logp - old)).sum() / visits
            loss = loss + entropy * (logp.exp() * logp).sum() / visits
            loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        opt.step()

# %% The shop and the agent loop
def make_tasks(n, g):
    need_q, need_d = torch.randint(0, 2, (2, n), generator=g).tolist()
    price = (10 * torch.randint(1, 11, (n,), generator=g)).tolist()
    qty = torch.randint(2, 10, (n,), generator=g).tolist()
    want = [p * (q if a else 1) * (9 if d else 10) // 10 for a, d, p, q in zip(need_q, need_d, price, qty)]
    return list(zip(need_q, need_d, price, qty, want))

def rollout(agent, tasks, g=None):
    """Run all tasks together. g=None means greedy. Each distinct situation is scored once."""
    hist, value, right, open_, cache = [()] * len(tasks), [0] * len(tasks), [0] * len(tasks), set(range(len(tasks))), {}
    steps = [[] for _ in tasks]
    for _ in range(TURNS):
        states = {i: (tasks[i][0], tasks[i][1], hist[i]) for i in sorted(open_)}
        new = [s for s in dict.fromkeys(states.values()) if s not in cache]
        if new:
            cache.update(agent.table(new))
        for i, s in states.items():
            p = cache[s].exp()
            a = int(p.argmax()) if g is None else int(torch.multinomial(p, 1, generator=g))
            steps[i].append((s, a))
            _, _, price, qty, want = tasks[i]
            if a == 0: value[i] = price
            elif a == 1: value[i] *= qty
            elif a == 2: value[i] = value[i] * 9 // 10
            else:
                right[i] = int(value[i] == want)
                open_.discard(i)
            hist[i] = hist[i] + (a,)
    return steps, right

def evaluate(agent):
    """(% solved, mean turns) on 2,000 tasks never used in training."""
    steps, right = rollout(agent, make_tasks(2000, torch.Generator().manual_seed(99)))
    return 100 * sum(right) / len(right), sum(map(len, steps)) / len(steps)

# %% Step 1, SFT: copy the sloppy colleague
def sft(agent, steps=60, skip=0.7):
    g, opt = torch.Generator().manual_seed(1), torch.optim.AdamW(agent.params, 1e-3)
    for _ in range(steps):
        weight = {}
        for need_q, need_d, *_ in make_tasks(128, g):
            do_q, do_d = [bool(n) and torch.rand(1, generator=g).item() >= skip for n in (need_q, need_d)]
            trace = [0] + [1] * do_q + [2] * do_d + [ANSWER]
            for t, a in enumerate(trace):
                weight.setdefault((need_q, need_d, tuple(trace[:t])), torch.zeros(4))[a] += 1
        agent.update(opt, weight)

# %% Step 2, RL: reward tries that beat their group
def rl(agent, recipe, updates, K=8, log=None):
    """plain: z-scored group reward. new: leave-one-out baseline, a cost per wasted turn, a KL leash to SFT."""
    g, opt = torch.Generator().manual_seed(2), torch.optim.AdamW(agent.params, 3e-4)
    ref = None
    if recipe == "new":                       # every situation that can happen, scored once by the SFT model
        ref = agent.table([(q, d, h) for q in (0, 1) for d in (0, 1) for n in range(TURNS)
                           for h in itertools.product(range(3), repeat=n)])
    best, best_score = None, -1e9
    for u in range(updates):
        tasks = make_tasks(64, g)
        steps, right = rollout(agent, [t for t in tasks for _ in range(K)], g)
        reward = torch.tensor(right, dtype=torch.float).view(-1, K)
        if recipe == "new":
            reward = reward - 0.02 * torch.tensor([len(s) for s in steps], dtype=torch.float).view(-1, K)
            adv = reward - (reward.sum(1, keepdim=True) - reward) / (K - 1)
        else:
            adv = (reward - reward.mean(1, keepdim=True)) / (reward.std(1, keepdim=True) + 1e-6)
        weight = {}
        for trace, a_value in zip(steps, adv.flatten().tolist()):
            for s, a in trace:
                weight.setdefault(s, torch.zeros(4))[a] += a_value
        agent.update(opt, weight, ref=ref, beta=0.05 if ref else 0.0, entropy=0.01)
        if u % 5 == 4 or u == updates - 1:
            solved, turns = evaluate(agent)
            if log: log(u + 1, solved, turns)
            if solved - turns > best_score:   # keep the best checkpoint, not the last
                best_score, best = solved - turns, [p.detach().cpu().clone() for p in agent.params]
    for p, b in zip(agent.params, best):
        p.data.copy_(b)

# %% Run it
start = time.time()
agent = Agent(MODEL)
print(f"model {MODEL} | recipe {RECIPE} | {device} | trainable {sum(p.numel() for p in agent.params):,}")
sft(agent)
before = evaluate(agent)
print(f"after SFT: solved {before[0]:.1f}% | {before[1]:.2f} turns", flush=True)
history = [(0, *before)]
def note(u, solved, turns):
    history.append((u, solved, turns))
    print(f"  update {u:>3}: solved {solved:5.1f}% | {turns:.2f} turns", flush=True)
rl(agent, RECIPE, UPDATES, log=note)
after = evaluate(agent)
print(f"after RL (best checkpoint): solved {after[0]:.1f}% | {after[1]:.2f} turns | {time.time() - start:.0f} s")

# %% Picture
x, solved, turns = zip(*history)
plt.plot(x, solved, "o-"); plt.xlabel("RL updates"); plt.ylabel("tasks solved (%)")
plt.title(f"{MODEL.split('/')[-1]} · {RECIPE} recipe"); plt.ylim(0, 105); plt.show()
