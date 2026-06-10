import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.mock_db import ORDERS

def get_order_status(order_id: str) -> str:
    """
    Retrieves the status of a customer order given an order ID.
    Use this when the customer asks about their order, delivery, or shipment.

    Args:
        order_id: The order ID provided by the customer (e.g. ORD-1001)

    Returns:
        A string describing the order status, or an error message if not found.
    """
    order_id = order_id.strip().upper()
    order = ORDERS.get(order_id)

    if not order:
        return f"No order found with ID {order_id}. Please double-check the order ID."

    status_messages = {
        "processing": "is currently being processed and will ship within 1-2 business days",
        "shipped":    "has been shipped and is on its way to you",
        "delivered":  "has been delivered",
        "cancelled":  "has been cancelled",
    }

    status_text = status_messages.get(order["status"], order["status"])
    return (
        f"Order {order_id} ({order['item']}) placed on {order['date']} "
        f"{status_text}."
    )


# --- Tool schema for the OpenAI API ---
order_tool_schema = {
    "type": "function",
    "function": {
        "name": "get_order_status",
        "description": "Retrieves the status of a customer order given an order ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order ID, e.g. ORD-1001"
                }
            },
            "required": ["order_id"]
        }
    }
}