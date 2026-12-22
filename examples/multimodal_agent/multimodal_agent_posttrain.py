# %% [markdown]
# # Teaching an agent that looks at pictures
# **The story:** a new helper at a fruit stall looks at your basket, uses a calculator, and tells you what to pay.
# - **Multimodal:** it takes in more than one kind of thing, here a picture plus the steps it has already taken.
# - **Agent:** it works in steps with tools, instead of guessing in one go.
# - **Post-training:** the schooling that teaches a model how to behave. Two classes: first **copy** a teacher,
#   then **practise** while a checker says right or wrong.

# %% [markdown]
# ## 1. What the agent sees
# Each **red square** is one apple. A **yellow square** in the top corner is a SALE sticker (10% off).
# The price is **not** in the picture: the agent has to look it up with a tool.

# %% The pictures
def make_tasks(n, dev, g):                                        # n random baskets and the right total for each
    qty = torch.randint(1, 5, (n,), generator=g)                  # 1 to 4 apples
    sale = torch.randint(0, 2, (n,), generator=g)                 # sticker or not
    price = 10 * torch.randint(1, 11, (n,), generator=g)          # 10 to 100 for one apple
    img = 0.2 * torch.rand((n, 3, 16, 16), generator=g)           # dark, grainy background
    spot = torch.rand((n, 4), generator=g).argsort(1) < qty[:, None]      # which of the 4 spots hold an apple
    for s in range(4):
        img[spot[:, s], 0, 9:12, 4 * s:4 * s + 3] = 1.0           # a red square
    img[sale == 1, :2, 1:4, 12:15] = 1.0                          # red + green = a yellow sticker
    truth = torch.where(sale == 1, price * qty * 9 // 10, price * qty)
    return [x.to(dev) for x in (img, qty, sale, price, truth)]
def show(images, titles, colors, header):                         # four pictures side by side
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    for ax, img, title, color in zip(axes, images, titles, colors):
        ax.imshow(img.permute(1, 2, 0).cpu().numpy()); ax.axis("off"); ax.set_title(title, fontsize=10, color=color)
    fig.suptitle(header, weight="bold"); plt.tight_layout(); plt.show()
def examples(dev):                                                # one easy, one to count, one on sale, one both
    task = make_tasks(200, dev, torch.Generator().manual_seed(5))
    pick = [((task[1] == q) & (task[2] == s)).nonzero()[0].item() for q, s in [(1, 0), (3, 0), (1, 1), (4, 1)]]
    return [x[pick] for x in task]
img, qty, sale, price, truth = examples("cpu")
show(img, [f"{q} apple(s){', SALE' if s else ''}\nprice {p}, pay {t}"
           for q, s, p, t in zip(qty.tolist(), sale.tolist(), price.tolist(), truth.tolist())],
     ["black"] * 4, "What the agent sees")

# %% [markdown]
# ## 2. The agent: eyes and a brain
# The **eyes** turn the picture into 64 numbers. The **brain** reads them, plus the steps so far, and picks a tool:
# look up the **price**, **x2 / x3 / x4**, take the **sale** off, or **answer**.
# Real models use a huge vision encoder and a language model, trained before these classes. Ours are tiny and start
# empty, so you can watch everything.

# %% Eyes and brain
import torch.nn as nn
import torch.nn.functional as F
TOOLS = ["price", "x2", "x3", "x4", "sale", "answer"]
PRICE, SALE, ANSWER, NOTHING, TURNS = 0, 4, 5, 6, 5
class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        self.eyes = nn.Sequential(nn.Conv2d(3, 16, 4, stride=4), nn.ReLU(), nn.Flatten(), nn.Linear(256, 64), nn.ReLU())
        self.brain = nn.Sequential(nn.Linear(64 + TURNS * 7, 128), nn.ReLU(), nn.Linear(128, len(TOOLS)))
    def forward(self, seen, used):                                # what the eyes saw + tools used so far
        return self.brain(torch.cat([seen, F.one_hot(used, 7).flatten(1).float()], 1))
def think(agent, img, used):                                      # the brain's choice at every step at once
    seen = agent.eyes(img).repeat_interleave(TURNS, 0)
    return agent(seen, used.flatten(0, 1)).view(len(img), TURNS, -1)
flow({"copy": ["picture|3x16x16", "eyes|64 numbers", "brain|pick a tool", "same as teacher?"],
      "practise": ["picture|3x16x16", "eyes|64 numbers", "brain|pick a tool", "8 tries", "checker|right or wrong",
                   "beat the average?"]},
     new=["8 tries", "checker", "beat the average?"], title="Same agent, two classes")

# %% [markdown]
# ## 3. One job, step by step
# The agent picks a tool, the tool changes the number it is holding, and it goes again until it says **answer**.
# Then a tiny program, the **checker**, compares that number with the true total. No human needed.

# %% The loop and the checker
def rollout(agent, task, greedy=False):                           # many jobs at once
    img, qty, sale, price, truth = task
    seen = agent.eyes(img)                                        # look once
    used = torch.full((len(truth), TURNS), NOTHING, device=truth.device)
    hand = torch.zeros_like(truth)                                # the number the agent is holding
    done = right = hand.bool()
    history, picks, alive = [], [], []
    for t in range(TURNS):
        scores = agent(seen, used)
        a = scores.argmax(1) if greedy else torch.distributions.Categorical(logits=scores).sample()
        live = ~done
        history.append(used.clone()); picks.append(a); alive.append(live)
        hand = torch.where(live & (a == PRICE), price, hand)      # fetch the price of one apple
        times = torch.where((a >= 1) & (a <= 3), a + 1, 1)        # x2, x3, x4
        hand = torch.where(live, hand * times, hand)
        hand = torch.where(live & (a == SALE), hand * 9 // 10, hand)
        right = right | (live & (a == ANSWER) & (hand == truth))  # the checker
        done = done | (a == ANSWER)
        used[:, t] = torch.where(live, a, NOTHING)
    return torch.stack(history, 1), torch.stack(picks, 1), torch.stack(alive, 1), right
def report(agent, header):                                        # the same four jobs, and what the agent did
    task = examples(next(agent.parameters()).device)
    with torch.no_grad():
        _, picks, alive, right = rollout(agent, task, greedy=True)
    titles = [" > ".join(TOOLS[a] for a, on in zip(row, keep) if on) + ("\nRIGHT" if ok else "\nWRONG")
              for row, keep, ok in zip(picks.tolist(), alive.tolist(), right.tolist())]
    show(task[0], titles, ["green" if ok else "red" for ok in right.tolist()], header)
def solved(agent, blindfold=False):                               # % right on 2,000 new baskets
    task = make_tasks(2000, next(agent.parameters()).device, torch.Generator().manual_seed(99))
    if blindfold:
        task[0] = torch.zeros_like(task[0])                       # a black picture
    with torch.no_grad():
        return rollout(agent, task, greedy=True)[3].float().mean().item() * 100

# %% [markdown]
# ## 4. Class 1: copy the teacher (SFT, supervised fine-tuning)
# For 3 apples on sale, a good helper does **price > x3 > sale > answer**.
# Our teacher is careless: 7 times in 10 they forget to count, and 7 times in 10 they miss the sticker.
# The agent learns to do what it is shown, bad habits included.

# %% Class 1: copy
def copy_teacher(agent, steps=300, forgets=0.7):
    dev = next(agent.parameters()).device
    opt, g = torch.optim.Adam(agent.parameters(), 3e-3), torch.Generator().manual_seed(1)
    turn = torch.arange(TURNS, device=dev)
    for _ in range(steps):
        img, qty, sale, _, _ = make_tasks(512, dev, g)
        counts = (qty > 1) & (torch.rand(512, device=dev) >= forgets)        # did the teacher count this time?
        checks = (sale == 1) & (torch.rand(512, device=dev) >= forgets)      # and notice the sticker?
        taught = torch.full((512, TURNS), ANSWER, device=dev)                # the teacher's steps
        taught[:, 0] = PRICE
        taught[:, 1] = torch.where(counts, qty - 1, torch.where(checks, SALE, ANSWER))
        taught[counts & checks, 2] = SALE
        used = torch.where(turn < turn[:, None], taught[:, None], NOTHING)   # what was done before each step
        live = turn < (2 + counts.long() + checks.long())[:, None]
        loss = F.cross_entropy(think(agent, img, used)[live], taught[live])  # guess the teacher's next step
        opt.zero_grad(); loss.backward(); opt.step()
    return agent
torch.manual_seed(0)
copier = copy_teacher(Agent().to(device))
report(copier, "After copying the teacher")

# %% [markdown]
# ## 5. Class 2: practise with the checker (GRPO)
# 1. Give the agent the **same basket 8 times**. It does not choose the same way every time.
# 2. The checker marks each try: 1 for right, 0 for wrong.
# 3. Compare each try with the **group average**. Better than average: do more of that. Worse: do less.
#
# Example: 2 of 8 tries are right, so the average is 0.25. Those 2 are pushed up, the other 6 gently down.
# This is **GRPO** (group relative policy optimisation) in its simplest one-step form.

# %% Class 2: practise
def practise(agent, rounds=100, tries=8):
    dev = next(agent.parameters()).device
    opt, g = torch.optim.Adam(agent.parameters(), 2e-3), torch.Generator().manual_seed(2)
    for _ in range(rounds):
        task = [x.repeat_interleave(tries, 0) for x in make_tasks(256, dev, g)]   # 8 copies of each basket
        with torch.no_grad():
            used, picks, alive, right = rollout(agent, task)
        score = right.float().view(-1, tries)
        better = ((score - score.mean(1, keepdim=True)) / (score.std(1, keepdim=True) + 1e-6)).view(-1, 1)
        logp = think(agent, task[0], used).log_softmax(-1)
        chosen = logp.gather(-1, picks[..., None])[..., 0]                        # how likely was what it did?
        curious = -(logp.exp() * logp).sum(-1)                                    # small bonus for still exploring
        loss = -((better * chosen + 0.01 * curious) * alive).sum() / alive.sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return agent
second = f"cuda:{ngpu - 1}" if ngpu > 1 else device               # use the second T4
student = Agent().to(second)
student.load_state_dict(copier.state_dict())                      # start where copying ended
practise(student)
report(student, "After practising with the checker")

# %% [markdown]
# ## 6. The blindfold test: is it really looking?
# A model can get points from habit alone. So show it a **black picture**: if its score does not drop,
# it was never using its eyes. **Guess first:** which of the two agents will drop?

# %% Blindfold
bars({"copier, sees": solved(copier), "copier, blindfold": solved(copier, blindfold=True),
      "practised, sees": solved(student), "practised, blindfold": solved(student, blindfold=True)},
     "Baskets priced right", "%", look="whose score falls when the picture turns black?")

# %% [markdown]
# ## What to remember
# - **Copying** teaches the steps, and also the teacher's blind spots.
# - **Practising with a checker** can fix them, as long as the agent sometimes stumbles on the right way.
# - **Test that it looks.** A score alone does not prove the picture was used.
# - **Real systems** let the agent edit the picture with tools ([VTool-R1](https://arxiv.org/html/2505.19255v4)),
#   learn when a tool is worth using ([AdaTooler-V](https://aclanthology.org/2026.findings-acl.898.pdf)), and some
#   skip the copying class ([IMAgent](https://arxiv.org/pdf/2512.08980v3)).
