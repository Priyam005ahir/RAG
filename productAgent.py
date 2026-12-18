from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
import requests

api_key=""

@tool
def all_product_shows() -> str:
    """This tool returns all available products from the store with their IDs and prices."""
    print("-> Tool Called: all_product_shows")
    response = requests.get("https://fakestoreapi.com/products")
    products = response.json()
    result = []
    for p in products:
        result.append(f"ID: {p['id']} | {p['title']} - ${p['price']}")
    return "\n".join(result)

@tool
def get_cart(cart_id: int = 1) -> str:
    """This tool returns the details of a specific cart using cart_id (default is 1)."""
    print(f"-> Tool Called: get_cart (cart_id={cart_id})")
    response = requests.get(f"https://fakestoreapi.com/carts/{cart_id}")
    return str(response.json())

@tool
def add_to_cart(product_id: int, quantity: int, user_id: int = 1) -> str:
    """This tool adds a product with a specific quantity to a user's cart (default user_id is 1)."""
    print(f"-> Tool Called: add_to_cart (product_id={product_id}, quantity={quantity})")
    payload = {
        "userId": user_id,
        "products": [{"productId": product_id, "quantity": quantity}]
    }
    response = requests.post("https://fakestoreapi.com/carts", json=payload)
    return f"Added to cart successfully! Response: {response.json()}"


@tool
def filter_products(category: str) -> str:
    """This tool filters products by category. Valid categories: 'electronics', 'jewelery', 'men's clothing', 'women's clothing'."""
    print(f"-> Tool Called: filter_products (category={category})")
    response = requests.get(f"https://fakestoreapi.com/products/category/{category}")
    products = response.json()
    
    if not products:
        return f"'{category}' category mein koi product nahi mila."
        
    result = []
    for p in products:
        result.append(f"ID: {p['id']} | {p['title']} - ${p['price']}")
    return "\n".join(result)

llm = ChatOpenAI(
    model="gpt-4o",
    api_key=api_key
)

tools_list = [
    all_product_shows, 
    get_cart, 
    add_to_cart, 
    #total_cart_show, 
    filter_products, 
    #single_product_show
]

llm_with_tools = llm.bind_tools(tools_list)

tool_map = {
    "all_product_shows": all_product_shows,
    "get_cart": get_cart,
    "add_to_cart": add_to_cart,
    #"total_cart_show": total_cart_show,
    "filter_products": filter_products,
    #"single_product_show": single_product_show
}

print("Agent Ready! (Band karne ke liye 'exit' likhein)\n")

while True:
    prompt = input("\nEnter your prompt: ")
    
    if prompt.lower() in ["exit", "quit", "bye"]:
        print("Agent was stoped")
        break
        
    if not prompt.strip():
        continue

    messages = [{"role": "user", "content": prompt}]
    response = llm_with_tools.invoke(messages)
    messages.append(response)

    while response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_output = tool_map[tool_name].invoke(tool_args)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": str(tool_output)
            })
        response = llm_with_tools.invoke(messages)
        messages.append(response)

    print("\nAgent:", response.content)