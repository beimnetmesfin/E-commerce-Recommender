
from html import escape

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse

from examples.demo_store.bamo_client import (
    BamoAPIError,
    BamoAuthenticationError,
    BamoClient,
    BamoConnectionError,
)
from examples.demo_store.catalog_data import DEMO_PRODUCTS
from examples.demo_store.catalog_sync import sync_catalog
from examples.demo_store.checkout_service import (
    CheckoutValidationError,
    build_demo_order_payload,
)
from examples.demo_store.config import get_settings
from examples.demo_store.customer_data import DEMO_CUSTOMERS
from examples.demo_store.customer_sync import sync_customers
from examples.demo_store.event_service import (
    load_recent_events,
    record_demo_events,
)


app = FastAPI(
    title="BAMO Demo Store",
    description="External e-commerce client integrating with BAMO.",
    version="0.5.0",
)

ALLOWED_STOREFRONT_EVENTS = {
    "view",
    "click",
    "like",
    "add_to_cart",
}


def get_bamo_client():
    """Create a BAMO client using server-side credentials."""

    settings = get_settings()

    if not settings.bamo_tenant_api_key:
        raise BamoAuthenticationError(
            "BAMO tenant API key is not configured."
        )

    return BamoClient(
        base_url=settings.bamo_api_base_url,
        api_key=settings.bamo_tenant_api_key,
        timeout=settings.request_timeout,
    )


def get_bamo_connection():
    """Check the connection using the configured tenant API key."""

    try:
        client = get_bamo_client()
        tenant = client.get_tenant_profile()

        return {
            "status": "connected",
            "message": "Successfully authenticated with BAMO.",
            "tenant": tenant,
        }

    except BamoAuthenticationError:
        return {
            "status": "authentication_failed",
            "message": (
                "BAMO rejected the tenant API key. "
                "Check your configured credentials."
            ),
            "tenant": None,
        }

    except BamoConnectionError:
        return {
            "status": "connection_failed",
            "message": (
                "Cannot reach BAMO. "
                "Check the BAMO server and API URL."
            ),
            "tenant": None,
        }

    except BamoAPIError as exc:
        return {
            "status": "api_error",
            "message": f"BAMO API error: {exc}",
            "tenant": None,
        }


def load_bamo_products(client):
    """Retrieve the tenant's products from BAMO."""

    response = client.list_products(limit=100, offset=0)

    if not isinstance(response, dict):
        raise BamoConnectionError(
            "BAMO returned an invalid product response."
        )

    products = response.get("items", [])

    if not isinstance(products, list):
        raise BamoConnectionError(
            "BAMO returned an invalid product list."
        )

    return products, response.get("total", len(products))


def load_bamo_customers(client):
    """Retrieve the tenant's customers from BAMO."""

    response = client.list_customers(limit=100, offset=0)

    if not isinstance(response, dict):
        raise BamoConnectionError(
            "BAMO returned an invalid customer response."
        )

    customers = response.get("items", [])

    if not isinstance(customers, list):
        raise BamoConnectionError(
            "BAMO returned an invalid customer list."
        )

    return customers, response.get("total", len(customers))


def render_sync_result(title, result):
    """Render synchronization statistics."""

    if not result:
        return ""

    return f"""
    <section class="panel success">
        <h2>{escape(title)}</h2>

        <div class="stats">
            <div>
                <strong>{result.get("created", 0)}</strong>
                <span>Created</span>
            </div>

            <div>
                <strong>{result.get("updated", 0)}</strong>
                <span>Updated</span>
            </div>

            <div>
                <strong>{result.get("unchanged", 0)}</strong>
                <span>Unchanged</span>
            </div>

            <div>
                <strong>{result.get("failed", 0)}</strong>
                <span>Failed</span>
            </div>
        </div>
    </section>
    """


def render_event_result(result):
    """Render the result of recording storefront events."""

    if not result:
        return ""

    event_counts = result.get("event_counts", {})

    count_html = "".join(
        f"""
        <div>
            <strong>{count}</strong>
            <span>{escape(event_type.replace("_", " ").title())}</span>
        </div>
        """
        for event_type, count in sorted(event_counts.items())
    )

    return f"""
    <section class="panel success">
        <h2>Event successfully recorded</h2>

        <p>
            BAMO accepted {result.get("created", 0)} interaction(s).
        </p>

        <div class="stats">
            {count_html}
        </div>
    </section>
    """


def render_order_result(result):
    """Render a successfully created BAMO order."""

    if not result:
        return ""

    external_id = escape(str(result.get("external_id", "Unknown")))
    order_id = escape(str(result.get("id", "Unknown")))
    status = escape(str(result.get("status", "Unknown")))
    total = escape(str(result.get("grand_total", "Unknown")))
    currency = escape(str(result.get("currency", "")))

    simulated = status == "paid"

    payment_label = (
        "Simulated paid order — no real payment was processed."
        if simulated
        else "Pending demo order — no payment was processed."
    )

    items = result.get("items", [])

    item_rows = ""

    for item in items:
        item_rows += f"""
        <tr>
            <td>{escape(str(item.get("product_title") or item.get("external_product_id") or "-"))}</td>
            <td>{escape(str(item.get("quantity", 0)))}</td>
            <td>{escape(str(item.get("unit_price", "-")))}</td>
        </tr>
        """

    if not item_rows:
        item_rows = """
        <tr>
            <td colspan="3" class="empty">
                Order was created. Item details were not returned.
            </td>
        </tr>
        """

    return f"""
    <section class="panel success">
        <h2>Order successfully created in BAMO</h2>

        <p><strong>External order ID:</strong> {external_id}</p>
        <p><strong>BAMO order ID:</strong> {order_id}</p>
        <p><strong>Status:</strong> {status}</p>
        <p><strong>Total:</strong> {total} {currency}</p>

        <p><strong>{payment_label}</strong></p>

        <h3>Order items</h3>

        <div class="table-wrapper">
            <table>
                <thead>
                    <tr>
                        <th>Product</th>
                        <th>Quantity</th>
                        <th>Unit price</th>
                    </tr>
                </thead>
                <tbody>
                    {item_rows}
                </tbody>
            </table>
        </div>
    </section>
    """


def render_storefront(
    connection,
    products=None,
    product_total=0,
    customers=None,
    customer_total=0,
    events=None,
    event_total=0,
    catalog_sync_result=None,
    customer_sync_result=None,
    event_result=None,
    order_result=None,
    error=None,
):
    """Render the external Demo Store dashboard."""

    status = connection["status"]
    message = escape(str(connection["message"]))

    status_labels = {
        "connected": "Connected",
        "not_configured": "Not configured",
        "authentication_failed": "Authentication failed",
        "connection_failed": "Connection failed",
        "api_error": "BAMO API error",
    }

    status_label = status_labels.get(status, "Unknown status")

    tenant_html = ""

    if connection.get("tenant"):
        tenant = connection["tenant"]

        tenant_html = f"""
        <section class="panel">
            <h2>Connected tenant</h2>

            <p>
                <strong>Name:</strong>
                {escape(str(tenant.get("tenant_name", "Unknown")))}
            </p>

            <p>
                <strong>Slug:</strong>
                {escape(str(tenant.get("tenant_slug", "Unknown")))}
            </p>

            <p>
                <strong>Tenant ID:</strong>
                {escape(str(tenant.get("tenant_id", "Unknown")))}
            </p>
        </section>
        """

    catalog_sync_html = render_sync_result(
        "Catalog synchronization completed",
        catalog_sync_result,
    )

    customer_sync_html = render_sync_result(
        "Customer synchronization completed",
        customer_sync_result,
    )

    event_result_html = render_event_result(event_result)
    order_result_html = render_order_result(order_result)

    error_html = ""

    if error:
        error_html = f"""
        <section class="panel error">
            <strong>Operation failed</strong>
            <p>{escape(str(error))}</p>
        </section>
        """

    customer_options = """
    <option value="">Guest customer</option>
    """

    for customer in customers or []:
        if not customer.get("is_active"):
            continue

        external_id = escape(str(customer.get("external_id", "")))
        display_name = escape(
            str(customer.get("display_name") or external_id)
        )

        customer_options += f"""
        <option value="{external_id}">
            {display_name}
        </option>
        """

    # Product table and interaction controls.
    product_rows = ""

    for product in products or []:
        external_product_id = escape(
            str(product.get("external_id", ""))
        )

        title = escape(str(product.get("title", "")))

        interaction_form = ""

        if product.get("is_active"):
            interaction_form = f"""
            <form method="post" action="/events/record">
                <input
                    type="hidden"
                    name="external_product_id"
                    value="{external_product_id}"
                >

                <select name="event_type" required>
                    <option value="view">View</option>
                    <option value="click">Click</option>
                    <option value="like">Like</option>
                    <option value="add_to_cart">Add to cart</option>
                </select>

                <select name="external_customer_id">
                    {customer_options}
                </select>

                <button type="submit">Record</button>
            </form>
            """

        product_rows += f"""
        <tr>
            <td>{external_product_id}</td>
            <td>{title}</td>
            <td>{escape(str(product.get("category") or "-"))}</td>
            <td>
                {escape(str(product.get("price", "")))}
                {escape(str(product.get("currency", "")))}
            </td>
            <td>{escape(str(product.get("stock", 0)))}</td>
            <td>
                {"Active" if product.get("is_active") else "Inactive"}
            </td>
            <td>{interaction_form}</td>
        </tr>
        """

    if not products:
        product_rows = """
        <tr>
            <td colspan="7" class="empty">
                No products found in BAMO.
            </td>
        </tr>
        """

    # Checkout product quantity controls.
    checkout_rows = ""

    for product in products or []:
        if not product.get("is_active"):
            continue

        external_id = escape(str(product.get("external_id", "")))
        title = escape(str(product.get("title", "")))
        price = escape(str(product.get("price", "0")))
        currency = escape(str(product.get("currency", "")))

        try:
            stock = max(0, int(product.get("stock", 0)))
        except (TypeError, ValueError):
            stock = 0

        checkout_rows += f"""
        <tr>
            <td>{title}</td>
            <td>{price} {currency}</td>
            <td>{stock}</td>
            <td>
                <input
                    type="number"
                    name="quantity__{external_id}"
                    min="0"
                    max="{stock}"
                    value="0"
                    class="quantity-input"
                    {"disabled" if stock == 0 else ""}
                >
            </td>
        </tr>
        """

    if not checkout_rows:
        checkout_rows = """
        <tr>
            <td colspan="4" class="empty">
                No active products available for checkout.
            </td>
        </tr>
        """

    # Customer table.
    customer_rows = ""

    for customer in customers or []:
        customer_rows += f"""
        <tr>
            <td>{escape(str(customer.get("external_id", "")))}</td>
            <td>{escape(str(customer.get("display_name") or "-"))}</td>
            <td>{escape(str(customer.get("email") or "-"))}</td>
            <td>
                {"Active" if customer.get("is_active") else "Inactive"}
            </td>
        </tr>
        """

    if not customers:
        customer_rows = """
        <tr>
            <td colspan="4" class="empty">
                No customers found in BAMO.
            </td>
        </tr>
        """

    # Recent event history.
    event_rows = ""

    for event in events or []:
        customer_id = event.get("customer_id")

        event_rows += f"""
        <tr>
            <td>{escape(str(event.get("event_type", "")))}</td>
            <td>{escape(str(event.get("product_id", "")))}</td>
            <td>{escape(str(customer_id or "Guest"))}</td>
            <td>{escape(str(event.get("session_id") or "-"))}</td>
            <td>{escape(str(event.get("occurred_at", "")))}</td>
        </tr>
        """

    if not events:
        event_rows = """
        <tr>
            <td colspan="5" class="empty">
                No events recorded yet.
            </td>
        </tr>
        """

    catalog_html = ""
    customer_html = ""
    checkout_html = ""
    interaction_html = ""
    event_history_html = ""

    if status == "connected":
        catalog_html = f"""
        <section class="panel">
            <div class="section-header">
                <div>
                    <h2>Product catalog</h2>
                    <p class="muted">
                        {escape(str(product_total))} products retrieved from BAMO.
                    </p>
                </div>

                <form method="post" action="/catalog/sync">
                    <button type="submit">Sync Catalog</button>
                </form>
            </div>

            <div class="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>External ID</th>
                            <th>Product</th>
                            <th>Category</th>
                            <th>Price</th>
                            <th>Stock</th>
                            <th>Status</th>
                            <th>Interaction</th>
                        </tr>
                    </thead>

                    <tbody>
                        {product_rows}
                    </tbody>
                </table>
            </div>
        </section>
        """

        checkout_html = f"""
        <section class="panel">
            <h2>Demo checkout</h2>

            <p class="muted">
                Select product quantities and submit a demo order
                to the authenticated BAMO tenant.
            </p>

            <form method="post" action="/checkout">
                <div class="table-wrapper">
                    <table>
                        <thead>
                            <tr>
                                <th>Product</th>
                                <th>Price</th>
                                <th>Available stock</th>
                                <th>Quantity</th>
                            </tr>
                        </thead>

                        <tbody>
                            {checkout_rows}
                        </tbody>
                    </table>
                </div>

                <div class="checkout-options">
                    <label for="checkout_customer">
                        Customer
                    </label>

                    <select
                        id="checkout_customer"
                        name="external_customer_id"
                    >
                        {customer_options}
                    </select>
                </div>

                <div class="checkout-options">
                    <label>
                        <input
                            type="checkbox"
                            name="simulate_paid"
                            value="yes"
                        >
                        Simulate a paid demo order
                    </label>
                </div>

                <p class="warning-note">
                    Demo only: no payment is collected and no real
                    payment provider is contacted. Simulated paid
                    orders create test purchase records in BAMO.
                </p>

                <button type="submit">Create Demo Order</button>
            </form>
        </section>
        """

        customer_html = f"""
        <section class="panel">
            <div class="section-header">
                <div>
                    <h2>Customer directory</h2>
                    <p class="muted">
                        {escape(str(customer_total))} customers retrieved from BAMO.
                    </p>
                </div>

                <form method="post" action="/customers/sync">
                    <button type="submit">Sync Customers</button>
                </form>
            </div>

            <div class="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>External ID</th>
                            <th>Customer</th>
                            <th>Email</th>
                            <th>Status</th>
                        </tr>
                    </thead>

                    <tbody>
                        {customer_rows}
                    </tbody>
                </table>
            </div>
        </section>
        """

        interaction_html = """
        <section class="panel">
            <h2>Customer interaction tracking</h2>

            <p class="muted">
                Choose a product, interaction type, and customer
                in the Product Catalog table. Select Guest customer
                to record an anonymous interaction.
            </p>

            <p>
                Supported interactions: view, click, like,
                and add to cart.
            </p>
        </section>
        """

        event_history_html = f"""
        <section class="panel">
            <h2>Recent customer interactions</h2>

            <p class="muted">
                {escape(str(event_total))} total events recorded in BAMO.
                Showing up to 50 recent records.
            </p>

            <div class="table-wrapper">
                <table>
                    <thead>
                        <tr>
                            <th>Event</th>
                            <th>BAMO Product ID</th>
                            <th>BAMO Customer ID</th>
                            <th>Session</th>
                            <th>Occurred At</th>
                        </tr>
                    </thead>

                    <tbody>
                        {event_rows}
                    </tbody>
                </table>
            </div>
        </section>
        """

    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">

        <title>BAMO Demo Store</title>

        <style>
            * {{
                box-sizing: border-box;
            }}

            body {{
                margin: 0;
                padding: 30px 18px;
                background: #f3f5f7;
                color: #0B1D2A;
                font-family: Arial, sans-serif;
            }}

            main {{
                max-width: 1200px;
                margin: 25px auto;
            }}

            h1 {{
                margin-bottom: 8px;
            }}

            h2 {{
                margin-top: 0;
            }}

            .muted {{
                color: #667085;
                font-size: 14px;
            }}

            .panel {{
                background: white;
                padding: 24px;
                margin: 20px 0;
                border-radius: 10px;
                box-shadow: 0 3px 14px rgba(0,0,0,0.04);
            }}

            .status {{
                padding: 18px;
                border-radius: 8px;
                margin: 20px 0;
                background: #eef2f5;
            }}

            .status.connected,
            .success {{
                background: #e7f5ec;
                color: #176b35;
            }}

            .status.failed,
            .error {{
                background: #fff0ed;
                color: #a12d1c;
            }}

            .section-header {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 20px;
                flex-wrap: wrap;
            }}

            button {{
                background: #FF8C00;
                color: white;
                border: none;
                padding: 11px 16px;
                border-radius: 6px;
                cursor: pointer;
                font-weight: bold;
                font-size: 13px;
            }}

            button:hover {{
                background: #e67e00;
            }}

            select,
            .quantity-input {{
                padding: 9px;
                margin: 3px 0;
                border: 1px solid #d0d5dd;
                border-radius: 5px;
                max-width: 180px;
                background: white;
            }}

            .quantity-input {{
                width: 90px;
            }}

            .checkout-options {{
                margin: 18px 0;
                display: flex;
                align-items: center;
                gap: 15px;
                flex-wrap: wrap;
            }}

            .warning-note {{
                padding: 13px;
                background: #fff7e8;
                color: #805000;
                border-radius: 6px;
                font-size: 13px;
                line-height: 1.5;
            }}

            .stats {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 15px;
            }}

            .stats div {{
                background: rgba(255,255,255,0.7);
                padding: 16px;
                border-radius: 7px;
            }}

            .stats strong {{
                display: block;
                font-size: 26px;
            }}

            .stats span {{
                font-size: 13px;
            }}

            .table-wrapper {{
                overflow-x: auto;
            }}

            table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 20px;
                min-width: 750px;
            }}

            th, td {{
                padding: 13px 12px;
                border-bottom: 1px solid #e5e7eb;
                text-align: left;
                font-size: 13px;
            }}

            th {{
                background: #f7f8fa;
            }}

            td form {{
                min-width: 260px;
            }}

            .empty {{
                text-align: center;
                color: #667085;
                padding: 30px;
            }}

            @media (max-width: 600px) {{
                .stats {{
                    grid-template-columns: repeat(2, 1fr);
                }}
            }}
        </style>
    </head>

    <body>
        <main>
            <h1>BAMO Demo Store</h1>

            <p class="muted">
                External e-commerce application
                connected to the BAMO recommendation platform.
            </p>

            <section class="status {
                'connected' if status == 'connected' else 'failed'
            }">
                <strong>{escape(status_label)}</strong>
                <p>{message}</p>
            </section>

            {tenant_html}

            {catalog_sync_html}

            {customer_sync_html}

            {event_result_html}

            {order_result_html}

            {error_html}

            {catalog_html}

            {checkout_html}

            {customer_html}

            {interaction_html}

            {event_history_html}

            <p class="muted">
                This storefront communicates with BAMO through
                its authenticated HTTP API. Tenant credentials
                remain on the server.
            </p>
        </main>
    </body>
    </html>
    """


def render_after_operation(
    connection,
    catalog_sync_result=None,
    customer_sync_result=None,
    event_result=None,
    order_result=None,
    error=None,
):
    """Reload BAMO data after a storefront operation."""

    products = []
    product_total = 0

    customers = []
    customer_total = 0

    events = []
    event_total = 0

    try:
        client = get_bamo_client()

        products, product_total = load_bamo_products(client)
        customers, customer_total = load_bamo_customers(client)
        events, event_total = load_recent_events(client)

    except (BamoAPIError, BamoConnectionError) as exc:
        if error is None:
            error = str(exc)

    return render_storefront(
        connection=connection,
        products=products,
        product_total=product_total,
        customers=customers,
        customer_total=customer_total,
        events=events,
        event_total=event_total,
        catalog_sync_result=catalog_sync_result,
        customer_sync_result=customer_sync_result,
        event_result=event_result,
        order_result=order_result,
        error=error,
    )


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "BAMO Demo Store",
    }


@app.get("/api/connection")
def connection_status():
    return get_bamo_connection()


@app.get("/", response_class=HTMLResponse)
def storefront_home():
    """Display connection, products, customers, and events."""

    connection = get_bamo_connection()

    if connection["status"] != "connected":
        return render_storefront(connection=connection)

    return render_after_operation(connection=connection)


@app.post("/catalog/sync", response_class=HTMLResponse)
def synchronize_catalog():
    """Synchronize the Demo Store catalog with BAMO."""

    connection = get_bamo_connection()

    if connection["status"] != "connected":
        return render_storefront(
            connection=connection,
            error=connection["message"],
        )

    sync_result = None
    error = None

    try:
        client = get_bamo_client()

        sync_result = sync_catalog(
            client=client,
            external_products=DEMO_PRODUCTS,
        )

    except (BamoAPIError, BamoConnectionError, ValueError) as exc:
        error = str(exc)

    return render_after_operation(
        connection=connection,
        catalog_sync_result=sync_result,
        error=error,
    )


@app.post("/customers/sync", response_class=HTMLResponse)
def synchronize_customers():
    """Synchronize Demo Store customers with BAMO."""

    connection = get_bamo_connection()

    if connection["status"] != "connected":
        return render_storefront(
            connection=connection,
            error=connection["message"],
        )

    sync_result = None
    error = None

    try:
        client = get_bamo_client()

        sync_result = sync_customers(
            client=client,
            external_customers=DEMO_CUSTOMERS,
        )

    except (BamoAPIError, BamoConnectionError, ValueError) as exc:
        error = str(exc)

    return render_after_operation(
        connection=connection,
        customer_sync_result=sync_result,
        error=error,
    )


@app.post("/events/record", response_class=HTMLResponse)
async def record_storefront_event(request: Request):
    """Record an interaction initiated from the storefront."""

    connection = get_bamo_connection()

    if connection["status"] != "connected":
        return render_storefront(
            connection=connection,
            error=connection["message"],
        )

    event_result = None
    error = None

    try:
        form = await request.form()

        external_product_id = str(
            form.get("external_product_id", "")
        ).strip()

        event_type = str(
            form.get("event_type", "")
        ).strip()

        external_customer_id = str(
            form.get("external_customer_id", "")
        ).strip()

        if not external_product_id:
            raise ValueError("A product must be selected.")

        if event_type not in ALLOWED_STOREFRONT_EVENTS:
            raise ValueError("Unsupported storefront event type.")

        client = get_bamo_client()

        event_data = {
            "external_product_id": external_product_id,
            "external_customer_id": (
                external_customer_id or None
            ),
            "event_type": event_type,
            "session_id": "BAMO-DEMO-STOREFRONT",
            "event_metadata": {
                "source": "demo_store",
                "interaction_origin": "storefront",
            },
        }

        event_result = record_demo_events(
            client=client,
            external_events=[event_data],
        )

    except (BamoAPIError, BamoConnectionError, ValueError) as exc:
        error = str(exc)

    return render_after_operation(
        connection=connection,
        event_result=event_result,
        error=error,
    )


@app.post("/checkout", response_class=HTMLResponse)
async def checkout(request: Request):
    """Create a validated demo order through the BAMO API."""

    connection = get_bamo_connection()

    if connection["status"] != "connected":
        return render_storefront(
            connection=connection,
            error=connection["message"],
        )

    order_result = None
    error = None

    try:
        form = await request.form()

        # Read only quantity fields generated by the checkout form.
        quantities = {
            key.removeprefix("quantity__"): value
            for key, value in form.items()
            if key.startswith("quantity__")
        }

        external_customer_id = str(
            form.get("external_customer_id", "")
        ).strip()

        simulate_paid = form.get("simulate_paid") == "yes"

        client = get_bamo_client()

        products, _ = load_bamo_products(client)
        customers, _ = load_bamo_customers(client)

        order_payload = build_demo_order_payload(
            products=products,
            customers=customers,
            quantities=quantities,
            customer_external_id=external_customer_id or None,
            simulate_paid=simulate_paid,
        )

        order_result = client.create_order(order_payload)

        if not isinstance(order_result, dict):
            raise BamoConnectionError(
                "BAMO returned an invalid order response."
            )

    except (
        BamoAPIError,
        BamoConnectionError,
        CheckoutValidationError,
        ValueError,
    ) as exc:
        error = str(exc)

    return render_after_operation(
        connection=connection,
        order_result=order_result,
        error=error,
    )
