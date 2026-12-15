
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


class BamoAPIError(Exception):
    """An error returned by the BAMO API."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code


class BamoAuthenticationError(BamoAPIError):
    """The tenant API key was rejected by BAMO."""


class BamoConnectionError(BamoAPIError):
    """The demo store could not reach BAMO."""


class BamoClient:
    """HTTP client for communicating with the BAMO SaaS API."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 10,
    ) -> None:
        if not api_key:
            raise ValueError("A BAMO tenant API key is required.")

        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        query: dict | None = None,
    ) -> dict:
        """Send an authenticated JSON request to BAMO."""

        url = f"{self.base_url}{path}"

        if query:
            url = f"{url}?{urlencode(query)}"

        headers = {
            "X-API-Key": self.api_key,
            "Accept": "application/json",
        }

        body = None

        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload).encode("utf-8")

        request = Request(
            url=url,
            data=body,
            headers=headers,
            method=method,
        )

        try:
            with urlopen(
                request,
                timeout=self.timeout,
            ) as response:
                raw_response = response.read()

            if not raw_response:
                return {}

            result = json.loads(raw_response.decode("utf-8"))

        except HTTPError as exc:
            try:
                error_body = json.loads(
                    exc.read().decode("utf-8")
                )

                detail = (
                    error_body.get(
                        "detail",
                        "BAMO rejected the request.",
                    )
                    if isinstance(error_body, dict)
                    else "BAMO rejected the request."
                )

            except (ValueError, AttributeError):
                detail = "BAMO rejected the request."

            if exc.code in (401, 403):
                raise BamoAuthenticationError(
                    str(detail),
                    status_code=exc.code,
                ) from exc

            raise BamoAPIError(
                str(detail),
                status_code=exc.code,
            ) from exc

        except (URLError, TimeoutError, OSError) as exc:
            raise BamoConnectionError(
                "Could not connect to the BAMO API. "
                "Check that the BAMO server is running."
            ) from exc

        except (ValueError, UnicodeDecodeError) as exc:
            raise BamoConnectionError(
                "BAMO returned an invalid JSON response."
            ) from exc

        if not isinstance(result, dict):
            raise BamoConnectionError(
                "BAMO returned an unexpected response."
            )

        return result

    def get_tenant_profile(self) -> dict:
        """Retrieve the authenticated tenant's identity."""

        return self._request(
            method="GET",
            path="/api/v1/auth/me",
        )

    def list_products(
        self,
        limit: int = 100,
        offset: int = 0,
    ) -> dict:
        """List products belonging to the authenticated tenant."""

        return self._request(
            method="GET",
            path="/api/v1/products/",
            query={
                "limit": limit,
                "offset": offset,
            },
        )

    def create_product(self, product_data: dict) -> dict:
        """Create a product in the authenticated tenant's catalog."""

        return self._request(
            method="POST",
            path="/api/v1/products/",
            payload=product_data,
        )

    def update_product(
        self,
        product_id: str,
        update_data: dict,
    ) -> dict:
        """Update a tenant-owned product using its BAMO UUID."""

        return self._request(
            method="PATCH",
            path=f"/api/v1/products/{product_id}",
            payload=update_data,
        )

    def list_customers(
        self,
        limit: int = 100,
        offset: int = 0,
        is_active: bool | None = None,
    ) -> dict:
        """List customers belonging to the authenticated tenant."""

        query = {
            "limit": limit,
            "offset": offset,
        }

        if is_active is not None:
            query["is_active"] = is_active

        return self._request(
            method="GET",
            path="/api/v1/customers/",
            query=query,
        )

    def create_customer(self, customer_data: dict) -> dict:
        """Create a customer for the authenticated tenant."""

        return self._request(
            method="POST",
            path="/api/v1/customers/",
            payload=customer_data,
        )

    def update_customer(
        self,
        customer_id: str,
        update_data: dict,
    ) -> dict:
        """Update a tenant-owned customer using its BAMO UUID."""

        return self._request(
            method="PATCH",
            path=f"/api/v1/customers/{customer_id}",
            payload=update_data,
        )

    def create_event(self, event_data: dict) -> dict:
        """Record a customer interaction in BAMO."""

        return self._request(
            method="POST",
            path="/api/v1/events/",
            payload=event_data,
        )

    def list_events(
        self,
        limit: int = 50,
        offset: int = 0,
        customer_id: str | None = None,
        product_id: str | None = None,
        event_type: str | None = None,
    ) -> dict:
        """List events belonging to the authenticated tenant."""

        query = {
            "limit": limit,
            "offset": offset,
        }

        if customer_id is not None:
            query["customer_id"] = customer_id

        if product_id is not None:
            query["product_id"] = product_id

        if event_type is not None:
            query["event_type"] = event_type

        return self._request(
            method="GET",
            path="/api/v1/events/",
            query=query,
        )

    def create_order(self, order_data: dict) -> dict:
        """Create an order for the authenticated tenant."""

        return self._request(
            method="POST",
            path="/api/v1/orders/",
            payload=order_data,
        )

    def get_order(self, order_id: str) -> dict:
        """Retrieve a tenant-owned order using its BAMO UUID."""

        return self._request(
            method="GET",
            path=f"/api/v1/orders/{order_id}",
        )

    def list_orders(
        self,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
    ) -> dict:
        """List orders belonging to the authenticated tenant."""

        query = {
            "limit": limit,
            "offset": offset,
        }

        if status is not None:
            query["status"] = status

        return self._request(
            method="GET",
            path="/api/v1/orders/",
            query=query,
        )
