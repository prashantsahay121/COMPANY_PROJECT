from graph import graph

if __name__ == "__main__":
    query = input("Ask your question: ")
    result = graph.invoke({"query": query})
    print("\nFinal Response:\n")
    print(result["response"])
