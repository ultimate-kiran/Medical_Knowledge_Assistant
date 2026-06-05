"""Demo script to execute an agentic RAG query on the Medical Knowledge Assistant."""

import json
from agents.orchestrator import run_query

def main():
    query = "What is the first-line treatment for Type 2 Diabetes?"
    print(f"Executing Query: '{query}'...")
    print("-" * 60)
    
    result = run_query(query)
    
    print("\nRESPONSE ANSWER:")
    print(result.get("answer"))
    print("-" * 60)
    print("\nMETADATA:")
    print(f"Intent: {result.get('intent')}")
    print(f"Strategy: {result.get('strategy')}")
    print(f"Is Grounded: {result.get('is_grounded')}")
    print(f"Execution Time: {result.get('time_ms')} ms")
    print("-" * 60)
    
    # Save output to query_result.json
    with open("query_result.json", "w") as f:
        json.dump(result, f, indent=2)
    print("Saved result to query_result.json")

if __name__ == "__main__":
    main()
