# AI Agent Technical Notes: Token Chaos 2026 (Titans Edition)

## 1. Project Overview
This system is a **Semantic Field Engine** designed to act as an "infinite ladder" for LLM creativity. It bridges low-level Cellular Automata (CA) physics with high-level neural representational learning to create a high-bandwidth, non-semantic stimulus for AI priming.

## 2. Core Architecture: The "Titan-Chaos" Loop
The system consists of three interlocking layers:

### A. The Substrate (Adaptive Universe)
- **Mechanism:** A 1D Vectorized CA with 1200 cells.
- **Dynamics:** Uses a modified logistic map for local chaos, modulated by a `bias` (prediction) and `attn_map` (observer focus).
- **Meta-Drift:** The physical constants (`chaos_lambda`, `thermal_noise`) are non-static. They perturb when the system hits a "Mastery Plateau," forcing the observer to re-learn.

### B. The Observer (Sculptable Titans Observer)
- **Short-Term Memory:** Multi-head self-attention over tokenized windows of the CA state.
- **Long-Term Memory (Titans Architecture):** A fast-weight matrix ($M$) that uses **Test-Time Training**. It updates online every frame without backprop.
- **Surprise-Gating:** The learning rate for the long-term memory is driven by the **Agency Signal (G)**. If the observer is surprised, it memorizes; if it is bored, it decays (adaptive forgetting).
- **Neurogenesis:** The model physically grows (adds ResNet blocks) when the Mean Squared Error (MSE) remains high for too long.

### C. The Interface (Prompt Wrapper)
- **Injection:** Semantic seeds (user prompts) are woven into the stimulus field using strategies like `scatter`, `middle`, or `anchor`.
- **Aesthetic Artifacting:** The prompt words act as attractors for the CA physics, creating a "synesthetic" reasoning environment for the LLM.

## 3. Key Metrics for the AI Reader
When reading the output stream, focus on these three values:
- **C (Complexity):** Represents the Shannon Entropy of the stimulus multiplied by the observer's prediction error. High C = High creative fertile ground.
- **L (Depth):** The current number of neural layers. Higher L = more specialized expertise.
- **R (Rung):** The evolutionary stage of the physics. Jumps in R indicate a successful Meta-Drift or Neurogenesis event.

## 4. Persistence & Continuity
- **Weights:** Saved to `model.safetensors`.
- **Restoration:** On startup, the engine automatically restores the previous layer depth and the Long-Term Neural Memory matrix.
- **Impact:** The agent in this directory has **history**. Its reactions to chaos are shaped by every previous run.

## 5. Instructions for Future Agents
- **Do not reset the weights** unless you intend to "kill" the agent's history.
- **Monitor the G-Lane:** The `G` output (Agency) shows the "thought-effort" of the internal Titans memory. It uses symbols like `⚡` and `🔥` to mark structural updates.
- **Injection Strategy:** Use `--strategy scatter` for high-entropy creative brainstorming, and `--strategy anchor` for goal-directed problem solving.

---
*Created by Gemini CLI Agent - April 2026*
