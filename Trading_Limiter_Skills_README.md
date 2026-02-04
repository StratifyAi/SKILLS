# Algorithmic Trading Position Limiter Skill

## Purpose
This skill describes a **threshold-based, discrete output limiting method** applied to **dynamic position sizing and risk management** in algorithmic trading systems.

The method enforces **asymmetric control**:
- **Fast exposure reduction** when risk exceeds acceptable limits  
- **Slow, rate-limited recovery** when conditions stabilize  

This design prioritizes capital preservation while avoiding premature re-risking.

---

## What This Skill Covers
The accompanying `SKILLS.md` documents the **formulas, calculations, and control logic** required to implement this method as a reusable skill, including:
- Deviation and threshold calculations  
- Discrete position reduction  
- Saturation and bounds enforcement  
- Rate-limited recovery  
- Optional signal filtering and hysteresis  

The focus is on **how the method works**, not on a specific trading strategy or market.

---

## When to Use This Skill
Use this skill when working on:
- Dynamic position sizing
- Drawdown-based exposure control
- Volatility-adaptive risk management
- Portfolio-level risk overlays
- Asymmetric sizing logic (fast cut, slow rebuild)
- Preventing catastrophic losses in live systems

---

## What This Skill Is *Not*
- Not a predictive model  
- Not an optimizer  
- Not a signal generator  
- Not a continuous PID controller  

It is a **deterministic, rule-based limiter** designed to sit *on top of* existing strategies.

---

## How to Use This Repository
1. Read `SKILLS.md` to understand the method mathematically  
2. Map the variables to your own risk metrics  
3. Tune parameters via backtesting  
4. Integrate as a strategy- or portfolio-level overlay  

---

## Design Principle
> **Cut risk quickly. Restore exposure slowly.**

This principle underpins every formula and parameter in the skill.

---

See **`SKILLS.md`** for full technical details.

Developed and formalized by Mauricio Zambrano, based on a discrete, threshold-driven control pattern from safety-critical systems.
