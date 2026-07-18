from langchain.tools import tool

@tool
def get_greeting(name: str) -> str:
    """Returns a greeting message for the given name."""
    return f"Hello, {name}! Welcome to our tool."

result = get_greeting.invoke({"name": "Alice"})
print(result)  # Output: Hello, Alice! Welcome to our tool.

print(get_greeting.description)  # Output: Returns a greeting message for the given name.   
print(get_greeting.name)  # Output: get_greeting
print(get_greeting.args_schema)  # Output: {'name': <class 'str'>}