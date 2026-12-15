
DEMO_EVENTS = [
    {
        "external_customer_id": "CUSTOMER-001",
        "external_product_id": "STORE-001",
        "event_type": "view",
        "session_id": "DEMO-SESSION-001",
        "event_metadata": {
            "source": "demo_store",
            "page": "product_detail",
        },
    },
    {
        "external_customer_id": "CUSTOMER-001",
        "external_product_id": "STORE-002",
        "event_type": "click",
        "session_id": "DEMO-SESSION-001",
        "event_metadata": {
            "source": "demo_store",
            "page": "product_listing",
        },
    },
    {
        "external_customer_id": "CUSTOMER-001",
        "external_product_id": "STORE-001",
        "event_type": "add_to_cart",
        "session_id": "DEMO-SESSION-001",
        "event_metadata": {
            "source": "demo_store",
            "quantity": 1,
        },
    },
    {
        "external_customer_id": "CUSTOMER-002",
        "external_product_id": "STORE-003",
        "event_type": "view",
        "session_id": "DEMO-SESSION-002",
        "event_metadata": {
            "source": "demo_store",
            "page": "product_detail",
        },
    },
    {
        "external_customer_id": "CUSTOMER-002",
        "external_product_id": "STORE-003",
        "event_type": "like",
        "session_id": "DEMO-SESSION-002",
        "event_metadata": {
            "source": "demo_store",
        },
    },
    {
        "external_customer_id": None,
        "external_product_id": "STORE-005",
        "event_type": "click",
        "session_id": "GUEST-SESSION-001",
        "event_metadata": {
            "source": "demo_store",
            "visitor_type": "guest",
        },
    },
]
