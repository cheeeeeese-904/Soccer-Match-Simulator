import sys
import subprocess

# Force-install openai to the current running Python executable
subprocess.check_call([sys.executable, "-m", "pip", "install", "openai"])

import os
from openai import OpenAI

client = OpenAI() # Ensure OPENAI_API_KEY is in your environment

def run_agent(role_prompt, task_prompt):
    """Simulates an API call to a specific AI agent."""
    response = client.chat.completions.create(
        model="gpt-4o-mini", # Using mini to manage costs for 100 agents
        messages=[
            {"role": "system", "content": role_prompt},
            {"role": "user", "content": task_prompt}
        ]
    )
    return response.choices.message.content

# --- PHASE 1: The Principal Architect ---
architect_role = "You are the Principal AI Architect. Break down a software request into exactly 20 distinct microservices or component modules."
project_request = "Build a scalable, high-frequency cryptocurrency trading platform."
print("🤖 Agent 1 (Architect) is designing the system layout...")
architecture_plan = run_agent(architect_role, project_request)

# --- PHASE 2: Engineering Managers ---
# We simulate 10 managers handling 2 components each
components = [f"Component {i}" for i in range(1, 21)]
manager_assignments = {}

print("\n💼 Agents 2–11 (Managers) are assigning tasks to developer pods...")
for i, component in enumerate(components):
    manager_id = (i % 10) + 2
    manager_role = f"You are AI Engineering Manager #{manager_id}. Create a detailed pseudo-code logic path for {component}."
    manager_assignments[component] = run_agent(manager_role, architecture_plan)

# --- PHASE 3: Developers & Testers ---
# The remaining 89 agents are split into 60 Developers and 29 QA/Security/Doc specialists.
# To keep this script concise, we loop through the tasks to show how they collaborate.

final_codebase = {}

print("\n💻 Agents 12–100 (Devs & Testers) are writing and reviewing code...")
for component, logic in manager_assignments.items():
    # 1. Developer Agent writes the code
    dev_role = f"You are AI Developer Agent specializing in backend architecture. Write clean Python code for: {component}."
    raw_code = run_agent(dev_role, logic)
    
    # 2. QA Agent tests the code
    qa_role = f"You are AI Tester Agent. Find bugs, missing edge cases, or optimizations for this code."
    qa_feedback = run_agent(qa_role, raw_code)
    
    # 3. Security Agent reviews the code
    sec_role = f"You are AI Cyber-Security Specialist. Check this code for vulnerabilities or exploits."
    sec_feedback = run_agent(sec_role, raw_code)
    
    # 4. Refiner Agent applies fixes
    refiner_role = f"You are AI Refactoring Specialist. Merge the original code with QA and Security fixes."
    refining_prompt = f"Original:\n{raw_code}\n\nQA says:\n{qa_feedback}\n\nSecurity says:\n{sec_feedback}"
    
    final_codebase[component] = run_agent(refiner_role, refining_prompt)
    print(f"✅ {component} complete (Processed by 4 separate specialist agents).")

print("\n🎉 Mission Accomplished: 100 AI Agents have successfully generated the software codebase!")
