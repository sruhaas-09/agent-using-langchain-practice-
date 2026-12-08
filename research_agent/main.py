import os
import json
from datetime import date

from dotenv import load_dotenv
from tavily import TavilyClient

from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_core.tools import tool

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from pydantic import BaseModel, Field

load_dotenv()

llm = ChatOllama(
    model="llama3.2",
    temperature=0
)

tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

checkpointer = InMemorySaver()

store = InMemoryStore()

@tool
def web_search(query: str) -> str:
    """Search the internet for relevant information."""

    try:
        results = tavily.search(
            query=query,
            max_results=3
        )

        return json.dumps(results["results"])

    except Exception as e:
        return f"Search failed: {str(e)}"


@tool
def calculator(a: float,b: float,operation: str) -> str:
    """Perform add, subtract, multiply or divide."""

    if operation == "add":
        return str(a + b)

    elif operation == "subtract":
        return str(a - b)

    elif operation == "multiply":
        return str(a * b)

    elif operation == "divide":
        if b == 0:
            return "Error: Division by zero"

        return str(a / b)

    return "Error: Unsupported operation"

@tool
def get_current_date() -> str:
    """Return the current date."""

    return date.today().isoformat()


namespace = ("user_001", "memories")

@tool
def save_memory(key: str, value: str) -> str:
    """Save a user preference or fact when requested."""
    store.put(
        namespace,
        key,
        {"information": value}
    )

    return "Memory saved successfully."

@tool
def retrieve_memory(key: str) -> str:
    """Retrieve previously stored user information."""

    memory = store.get(namespace, key)

    if memory is None:
        return "Memory not found."

    return memory.value["information"]


tools = [
    web_search,
    calculator,
    get_current_date,
    save_memory,
    retrieve_memory
]

class Plan(BaseModel):

    steps: list[str] = Field(
        description="Ordered steps to achieve the goal"
    )


class Replan(BaseModel):

    remaining_steps: list[str] = Field(
        description="Updated remaining execution steps"
    )


class Reflection(BaseModel):

    approved: bool = Field(
        description="Whether the goal is fully satisfied"
    )

    score: int = Field(
        ge=0,
        le=10,
         description="0 means completely incorrect, "
                    "10 means completely correct and complete."
    )

    feedback: str = Field(
        description="Mistakes and required improvements"
    )

# We have defined that the expected output must contain a field called steps, which is a list of strings.

planner = llm.with_structured_output(Plan)

replanner = llm.with_structured_output(Replan)

evaluator = llm.with_structured_output(Reflection)


executor = create_agent(
    model=llm,
    tools=tools,
    checkpointer=checkpointer,
    system_prompt="""
    You are an intelligent research and utility agent.

    Execute the assigned task using available tools.

    Use previous observations when necessary.

    Never invent tool results.
    Include source URLs for web-based information.
    Save user information only when requested.
    """
)


def initialize_state(goal):

    return {
        "goal": goal,
        "plan": [],
        "completed_steps": [],
        "observations": [],
        "reflection_history": [],
        "feedback": "",
        "final_answer": "",
        "iterations": 0,
        "status": "running"
    }


def run_agent(goal, thread_id="conversation_001"):

    MAX_ITERATIONS = 10
    MAX_REFLECTIONS = 3

    state = initialize_state(goal)

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 20
    }

    reflection_count = 0

    try:

        # Retrieve previously stored memories

        memories = [
            item.value
            for item in store.search(namespace, limit=10)
        ]

        # Generate initial plan

        initial_plan = planner.invoke(f"""
          User goal:
          {goal}

          Available tools and usage rules:
          - web_search:
          Use only when external information is required.
          - calculator:
          Use only when arithmetic calculations are required.
          - get_current_date:
          Use when the user asks for the current date.
          - save_memory:
          Use only when the user explicitly asks to remember
          or save information.
          - retrieve_memory:
          Use only when the query requires previously
          stored user information.
          Planning rules:
          - Generate only the minimum necessary steps.
          - Use only tools relevant to the user goal.
          - Do not use memory tools unnecessarily.
          - Do not invent tools.
          - Simple queries may require only one step.
          - Do not add steps that do not contribute to the goal.
          """)
        
        state["plan"] = initial_plan.steps.copy()

        print("Initial Plan:", state["plan"])

        # Main agent execution loop

        while state["iterations"] < MAX_ITERATIONS:

            state["iterations"] += 1

            # Execute next planned step

            if state["plan"]:

                current_step = state["plan"].pop(0)

                print("\nExecuting:", current_step)

                response = executor.invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": f"""
                                User goal: {goal}

                                Assigned step:
                                {current_step}

                                Previous observations:
                                {json.dumps(state["observations"])}

                                Evaluator feedback:
                                {state["feedback"]}

                                Execute only the assigned step.
                                """
                            }
                        ]
                    },
                    config=config
                )

                observation = response["messages"][-1].content

                state["completed_steps"].append(current_step)

                state["observations"].append({
                    "step": current_step,
                    "result": observation
                })

                print("Observation:", observation)

                # Replan using latest observations

                decision = replanner.invoke(
                    f"""
                    Goal: {goal}

                    Observations:
                    {json.dumps(state["observations"])}

                    Remaining steps:
                    {state["plan"]}

                    Update the remaining plan if necessary.

                    Do not repeat successful steps.

                    Return an empty list when enough
                    information has been collected.
                    """
                )

                state["plan"] = decision.remaining_steps

                continue

            # Generate consolidated answer

            answer = llm.invoke(
                f"""
                User goal:
                {goal}

                Observations:
                {json.dumps(state["observations"])}

                Previous answer:
                {state["final_answer"]}

                Evaluator feedback:
                {state["feedback"]}

                Generate the final response using
                the collected information.

                Preserve source URLs.
                Do not invent missing information.
                """
            )

            state["final_answer"] = answer.content

            # Reflection

            reflection = evaluator.invoke(
                f"""
                Original goal:
                {goal}

                Collected observations:
                {json.dumps(state["observations"])}

                Generated answer:
                {state["final_answer"]}

                Evaluate accuracy, relevance,
                completeness and consistency with
                the collected observations.

                Provide actionable feedback.
                """
            )

            reflection_count += 1

            state["reflection_history"].append(
                reflection.model_dump()
            )

            state["feedback"] = reflection.feedback

            print("\nReflection Score:", reflection.score)
            print("Feedback:", reflection.feedback)

            # Successful termination

            if reflection.approved and reflection.score >= 8:

                state["status"] = "completed"

                return state

            # Reflection termination

            if reflection_count >= MAX_REFLECTIONS:

                state["status"] = "reflection_limit_reached"

                return state

            # Replan based on reflection feedback

            updated_plan = replanner.invoke(
                f"""
                Goal: {goal}

                Observations:
                {json.dumps(state["observations"])}

                Current answer:
                {state["final_answer"]}

                Feedback:
                {state["feedback"]}

                Generate additional execution steps
                only if more information or tools
                are required.

                If only answer refinement is needed,
                return an empty list.
                """
            )

            state["plan"] = updated_plan.remaining_steps

        state["status"] = "iteration_limit_reached"

    except Exception as e:

        state["status"] = "failed"
        state["error"] = str(e)

    return state

while True:

    query = input("\nEnter your query: ")

    if query.lower() == "exit":
        break

    result = run_agent(
        goal=query,
        thread_id="conversation_001"
    )

    print("\nFinal Answer:")
    print(result["final_answer"])

    print("\nExecution Status:")
    print(result["status"])

    if result["status"] == "failed":
        print(result.get("error"))