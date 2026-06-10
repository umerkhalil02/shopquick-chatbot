import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.mock_db import INVENTORY


def check_inventory(product_name: str, size: str) -> str:
    """
    Checks whether a product is available in a specific size.
    Use this when the customer asks if a product is in stock or available in their size.

    Args:
        product_name: Name of the product (e.g. "Classic White Tee")
        size: The size to check (e.g. "M", "L", "9")

    Returns:
        A string indicating availability.
    """
    product = None
    for name, stock in INVENTORY.items():
        if product_name.lower() in name.lower():
            product = (name, stock)
            break

    if not product:
        return f"Product '{product_name}' was not found in our catalog."

    name, stock = product
    size = size.strip().upper()
    qty = stock.get(size, None)

    if (qty is None) or (qty == 0):
        available_sizes = [s for s, q in stock.items() if q > 0]
        return (
            f"Size {size} is either an invalid size or out of stock for {name}. "
            f"Available sizes: {', '.join(available_sizes) if available_sizes else 'none currently in stock'}."
        )

    return f"{name} in size {size} is in stock ({qty} units available)."


# --- Tool schema for the OpenAI API ---
inventory_tool_schema = {
    "type": "function",
    "function": {
        "name": "check_inventory",
        "description": "Checks whether a product is available in a specific size.",
        "parameters": {
            "type": "object",
            "properties": {
                "product_name": {
                    "type": "string",
                    "description": "Name of the product, e.g. 'Classic White Tee'",
                },
                "size": {
                    "type": "string",
                    "description": "The size to check, e.g. 'M', 'L', '9'",
                },
            },
            "required": ["product_name", "size"],
        },
    },
}
