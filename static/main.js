
/*
 * YE-BUNA E-COMMERCE STOREFRONT
 *
 * Backend: FastAPI (127.0.0.1:8000)
 * Dataset: products.csv (2,000 products)
 *
 * API ENDPOINTS:
 * GET  /api/products
 * GET  /api/products/{item_id}
 * GET  /api/recommendations/personalized
 * GET  /api/recommendations/similar/{item_id}
 * POST /api/events
 */

"use strict";


// ======================================================
// 1. API CONFIGURATION
// ======================================================

// Important:
// Your frontend may run on port 5500.
// Your FastAPI backend runs on port 8000.
// Therefore, use the full backend URL.

const API_BASE = "http://127.0.0.1:8000";

const API = {
    products: `${API_BASE}/api/products`,

    product: (id) =>
        `${API_BASE}/api/products/${encodeURIComponent(id)}`,

    personalized:
        `${API_BASE}/api/recommendations/personalized`,

    similar: (id) =>
        `${API_BASE}/api/recommendations/similar/${encodeURIComponent(id)}`,

    events: `${API_BASE}/api/events`
};


const PAGE_SIZE = 24;


// ======================================================
// 2. APPLICATION STATE
// ======================================================

const state = {
    products: [],
    offset: 0,
    total: null,
    category: "",
    query: "",
    sort: "relevance",
    loading: false
};


// ======================================================
// 3. USER AND SESSION MANAGEMENT
// ======================================================

function getUserId() {

    let id = localStorage.getItem("yebuna_user_id");

    if (!id) {

        const uniqueId = (
            window.crypto &&
            typeof window.crypto.randomUUID === "function"
        )
            ? window.crypto.randomUUID()
            : `${Date.now()}_${Math.random().toString(36).slice(2)}`;

        id = `guest_${uniqueId}`;

        localStorage.setItem("yebuna_user_id", id);
    }

    return id;
}


function getSessionId() {

    let id = sessionStorage.getItem("yebuna_session_id");

    if (!id) {

        id = `session_${Date.now()}_${Math.random()
            .toString(36)
            .slice(2, 9)}`;

        sessionStorage.setItem("yebuna_session_id", id);
    }

    return id;
}


// ======================================================
// 4. API REQUEST FUNCTIONS
// ======================================================

async function apiGet(url) {

    const response = await fetch(url, {

        method: "GET",

        headers: {
            "Accept": "application/json"
        }

    });

    if (!response.ok) {

        const body = await response.text().catch(() => "");

        throw new Error(
            `GET request failed: ${response.status} ${body.slice(0, 200)}`
        );
    }

    return response.json();
}


async function apiPost(url, payload) {

    const response = await fetch(url, {

        method: "POST",

        headers: {
            "Content-Type": "application/json",
            "Accept": "application/json"
        },

        body: JSON.stringify(payload)

    });

    if (!response.ok) {

        const body = await response.text().catch(() => "");

        throw new Error(
            `POST request failed: ${response.status} ${body.slice(0, 200)}`
        );
    }

    return response.status === 204
        ? null
        : response.json().catch(() => ({}));
}


// ======================================================
// 5. NORMALIZE API RESPONSES
// ======================================================

function normalizeList(data) {

    if (Array.isArray(data)) {

        return {
            items: data,
            total: data.length
        };
    }

    if (data && Array.isArray(data.items)) {

        return {
            items: data.items,
            total: Number.isFinite(data.total)
                ? data.total
                : data.items.length
        };
    }

    if (data && Array.isArray(data.products)) {

        return {
            items: data.products,
            total: Number.isFinite(data.total)
                ? data.total
                : data.products.length
        };
    }

    if (data && Array.isArray(data.recommendations)) {

        return {
            items: data.recommendations,
            total: data.recommendations.length
        };
    }

    if (data && Array.isArray(data.similar_products)) {

        return {
            items: data.similar_products,
            total: data.similar_products.length
        };
    }

    return {
        items: [],
        total: 0
    };
}


// ======================================================
// 6. GENERAL HELPER FUNCTIONS
// ======================================================

function safeText(value, fallback = "") {

    if (
        value === null ||
        value === undefined ||
        value === ""
    ) {
        return fallback;
    }

    return String(value);
}


function money(product) {

    const currency = product.currency || "";

    const amount = Number(product.price);

    if (!Number.isFinite(amount)) {

        return `${currency} ${product.price ?? ""}`.trim();
    }

    return `${currency} ${amount.toLocaleString(undefined, {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2
    })}`.trim();
}


function showToast(message) {

    const toast = document.getElementById("toast");

    if (!toast) return;

    toast.textContent = message;

    toast.classList.add("show");

    window.clearTimeout(showToast.timer);

    showToast.timer = window.setTimeout(() => {

        toast.classList.remove("show");

    }, 2600);
}


// ======================================================
// 7. USER BEHAVIOR TRACKING
// ======================================================

async function trackEvent(eventType, itemId) {

    if (
        itemId === undefined ||
        itemId === null
    ) {
        return;
    }

    // These are exactly the fields accepted by
    // your current FastAPI EventInput model.

    const payload = {

        user_id: getUserId(),

        item_id: Number(itemId),

        event_type: eventType

    };

    try {

        await apiPost(API.events, payload);

        console.log(
            "Ye-buna event saved:",
            eventType,
            itemId
        );

    } catch (error) {

        console.warn(
            "Event tracking failed:",
            error.message
        );
    }
}


// ======================================================
// 8. LOCAL CART
// ======================================================

function addLocalCartItem(itemId) {

    const cart = JSON.parse(
        localStorage.getItem("yebuna_cart") || "[]"
    );

    cart.push(String(itemId));

    localStorage.setItem(
        "yebuna_cart",
        JSON.stringify(cart)
    );

    updateCartCount();
}


function updateCartCount() {

    const count = document.getElementById("cart-count");

    if (!count) return;

    const cart = JSON.parse(
        localStorage.getItem("yebuna_cart") || "[]"
    );

    count.textContent = cart.length;
}


// ======================================================
// 9. PRODUCT CARD CREATION
// ======================================================

function createProductCard(product, scene = "product_list") {

    const article = document.createElement("article");

    article.className = "product-card";


    // Product link

    const link = document.createElement("a");

    link.className = "product-card-link";

   link.href =
    `http://127.0.0.1:5500/templates/product.html?id=${encodeURIComponent(product.item_id)}`;
    link.addEventListener("click", () => {

        trackEvent("click", product.item_id);

    });


    // Product image

    const imageWrap = document.createElement("div");

    imageWrap.className = "product-image-wrap";

    const img = document.createElement("img");

    img.className = "product-image";

    img.src = safeText(product.image_url);

    img.alt = safeText(product.title, "Product image");

    img.loading = "lazy";

    img.onerror = () => {

        img.remove();

        const fallback = document.createElement("span");

        fallback.className = "image-fallback";

        fallback.textContent = "Image unavailable";

        imageWrap.appendChild(fallback);
    };

    imageWrap.appendChild(img);


    // Product title

    const title = document.createElement("h3");

    title.className = "product-title";

    title.textContent = safeText(
        product.title,
        "Untitled product"
    );


    // Product rating

    const rating = document.createElement("div");

    rating.className = "product-rating";

    const ratingValue = Number(product.average_rating);

    rating.textContent =
        `★ ${Number.isFinite(ratingValue)
            ? ratingValue.toFixed(1)
            : "—"} `;

    const reviews = document.createElement("span");

    reviews.textContent =
        `(${safeText(product.total_reviews, "0")} reviews)`;

    rating.appendChild(reviews);


    // Product price

    const price = document.createElement("div");

    price.className = "product-price";

    price.textContent = money(product);


    // Product information

    const meta = document.createElement("div");

    meta.className = "product-meta";

    meta.textContent =
        `${safeText(product.category)} · ` +
        `${safeText(product.subcategory)} · ` +
        `Seller: ${safeText(product.creator_name)}`;


    link.append(
        imageWrap,
        title,
        rating,
        price,
        meta
    );


    // Product actions

    const actions = document.createElement("div");

    actions.className = "product-card-actions";


    // View details button

    const viewButton = document.createElement("a");

    viewButton.className = "card-button";

    viewButton.href = link.href;

    viewButton.textContent = "View details";

    viewButton.addEventListener("click", () => {

        trackEvent("click", product.item_id);

    });


    // Add to cart button

    const cartButton = document.createElement("button");

    cartButton.className = "card-button primary";

    cartButton.type = "button";

    cartButton.textContent = "Add to cart";

    cartButton.addEventListener("click", async () => {

        addLocalCartItem(product.item_id);

        await trackEvent(
            "add_to_cart",
            product.item_id
        );

        showToast("Added to your cart.");
    });


    actions.append(
        viewButton,
        cartButton
    );

    article.append(
        link,
        actions
    );

    return article;
}


// ======================================================
// 10. RENDER PRODUCT CARDS
// ======================================================

function renderCards(
    container,
    products,
    emptyMessage = "No products are available."
) {

    if (!container) return;

    container.replaceChildren();

    if (!products || products.length === 0) {

        const empty = document.createElement("div");

        empty.className = "empty-state";

        empty.textContent = emptyMessage;

        container.appendChild(empty);

        return;
    }

    products.forEach(product => {

        container.appendChild(
            createProductCard(product)
        );

    });
}


// ======================================================
// 11. LOAD POPULAR PRODUCTS
// ======================================================

async function getPopularProducts(limit = 10) {

    // Use only query parameters supported by FastAPI.

    const params = new URLSearchParams({

        limit: String(limit),

        offset: "0"

    });

    const data = await apiGet(
        `${API.products}?${params}`
    );

    const result = normalizeList(data);

    // Rank the returned catalogue products by actual sales.

    const products = result.items.slice().sort((a, b) => {

        return Number(b.total_sales || 0) -
            Number(a.total_sales || 0);

    });

    return products.slice(0, limit);
}


async function loadPopular(containerId = "popular-products") {

    const container = document.getElementById(containerId);

    if (!container) return [];

    try {

        const products = await getPopularProducts(10);

        renderCards(
            container,
            products,
            "No catalogue products are available."
        );

        console.log(
            "Popular products loaded:",
            products.length
        );

        return products;

    } catch (error) {

        renderCards(
            container,
            [],
            "Popular products could not be loaded. Check the FastAPI connection."
        );

        console.error(
            "Popular products error:",
            error
        );

        return [];
    }
}


// ======================================================
// 12. PERSONALIZED RECOMMENDATIONS
// ======================================================

async function loadPersonalized(
    containerId = "personalized-products",
    noteId = "personalized-note"
) {

    const container = document.getElementById(containerId);

    if (!container) return [];

    const note = document.getElementById(noteId);

    try {

        const params = new URLSearchParams({

            user_id: getUserId(),

            top_k: "10"

        });

        const data = await apiGet(
            `${API.personalized}?${params}`
        );

        const result = normalizeList(data);


        // CASE 1:
        // User has interaction history and recommendations exist.

        if (result.items.length > 0) {

            renderCards(
                container,
                result.items,
                "No recommendations available."
            );

            if (note) {

                note.textContent =
                    "Recommended for you based on your activity with Ye-buna.";

            }

            console.log(
                "Personalized recommendations loaded:",
                result.items.length
            );

            return result.items;
        }


        // CASE 2:
        // New customer with no interaction history.
        // Use popular products as a fallback.

        console.log(
            "New customer detected. Loading popular products as fallback."
        );

        const popularProducts = await getPopularProducts(10);

        renderCards(
            container,
            popularProducts,
            "Browse our catalogue to discover products."
        );

        if (note) {

            note.textContent =
                "Popular products are shown while Ye-buna learns your preferences through your interactions.";

        }

        return popularProducts;

    } catch (error) {

        console.error(
            "Personalized recommendation error:",
            error
        );

        // If personalized recommendation API fails,
        // try the catalogue as a fallback.

        try {

            const popularProducts = await getPopularProducts(10);

            renderCards(
                container,
                popularProducts,
                "No products are available."
            );

            if (note) {

                note.textContent =
                    "Showing popular catalogue products while personalized recommendations are unavailable.";

            }

            return popularProducts;

        } catch (fallbackError) {

            renderCards(
                container,
                [],
                "Recommendations and fallback products could not be loaded."
            );

            if (note) {

                note.textContent =
                    "The recommendation service is temporarily unavailable.";

            }

            console.error(
                "Recommendation fallback error:",
                fallbackError
            );

            return [];
        }
    }
}


// ======================================================
// 13. SEARCH PARAMETERS
// ======================================================

function currentSearchParams() {

    const params = new URLSearchParams(
        window.location.search
    );

    return {

        query: params.get("q") || "",

        category: params.get("category") || ""

    };
}


// ======================================================
// 14. LOAD PRODUCT CATALOGUE
// ======================================================

async function loadCatalog(reset = true) {

    if (state.loading) return;

    const grid = document.getElementById("all-products");

    if (!grid) return;


    if (reset) {

        state.offset = 0;

        state.products = [];

        grid.replaceChildren();
    }


    state.loading = true;

    const status = document.getElementById("catalog-status");

    const more = document.getElementById("load-more");

    if (status) {

        status.textContent =
            "Loading products from the Ye-buna catalogue...";

    }


    try {

        const params = new URLSearchParams({

            limit: String(PAGE_SIZE),

            offset: String(state.offset)

        });

        if (state.category) {

            params.set("category", state.category);

        }

        if (state.query) {

            params.set("q", state.query);

        }


        const data = await apiGet(
            `${API.products}?${params}`
        );

        const result = normalizeList(data);

        state.total = result.total;

        state.products.push(...result.items);


        result.items.forEach(product => {

            grid.appendChild(
                createProductCard(product, "catalog")
            );

        });


        if (status) {

            status.textContent =
                `Showing ${state.products.length} of ${state.total} products`;

        }


        if (more) {

            more.hidden =
                result.items.length < PAGE_SIZE ||
                (
                    state.total !== null &&
                    state.products.length >= state.total
                );

        }


        if (!result.items.length && reset) {

            renderCards(
                grid,
                [],
                "No products match your search. Try another keyword or category."
            );

        }

        console.log(
            "Catalogue products loaded:",
            state.products.length
        );

    } catch (error) {

        if (status) {

            status.textContent =
                "Could not load the product catalogue.";

        }

        if (reset) {

            renderCards(
                grid,
                [],
                "The product API could not be reached. Check your FastAPI server."
            );

        }

        console.error(
            "Catalogue error:",
            error
        );

        if (more) more.hidden = true;

    } finally {

        state.loading = false;

    }
}


// ======================================================
// 15. SEARCH FORM
// ======================================================

function setupSearch() {

    const form = document.getElementById("search-form");

    if (!form) return;

    const initial = currentSearchParams();

    const input = document.getElementById("search-input");

    const select = document.getElementById("search-category");


    if (input) {

        input.value = initial.query;

    }

    if (select && initial.category) {

        select.value = initial.category;

    }


   
form.addEventListener("submit", event => {

    event.preventDefault();

    const q = input
        ? input.value.trim()
        : "";

    const category = select
        ? select.value
        : "";

    const params = new URLSearchParams();

    if (q) {
        params.set("q", q);
    }

    if (category) {
        params.set("category", category);
    }

    // Navigate to the homepage inside the templates folder.
    const targetUrl = new URL(
        "/templates/index.html",
        window.location.origin
    );

    targetUrl.search = params.toString();
    targetUrl.hash = "catalog";

    window.location.href = targetUrl.href;

});

}


// ======================================================
// 16. CATEGORY FILTERS AND SORTING
// ======================================================

function setupFilters() {

    const filterBox = document.getElementById(
        "category-filters"
    );

    if (!filterBox) return;


    const initial = currentSearchParams();

    state.category = initial.category;


    filterBox.querySelectorAll("[data-category]").forEach(button => {

        button.classList.toggle(
            "active",
            button.dataset.category === state.category
        );


        button.addEventListener("click", () => {

            state.category = button.dataset.category;

            filterBox.querySelectorAll("[data-category]").forEach(b => {

                b.classList.toggle(
                    "active",
                    b === button
                );

            });

            loadCatalog(true);

        });

    });


    // Sorting

    const sort = document.getElementById("sort-select");

    if (sort) {

        sort.addEventListener("change", () => {

            state.sort = sort.value;

            const sorted = state.products.slice();


            if (state.sort === "price-low") {

                sorted.sort(
                    (a, b) => Number(a.price) - Number(b.price)
                );

            }

            if (state.sort === "price-high") {

                sorted.sort(
                    (a, b) => Number(b.price) - Number(a.price)
                );

            }

            if (state.sort === "rating") {

                sorted.sort(
                    (a, b) =>
                        Number(b.average_rating) -
                        Number(a.average_rating)
                );

            }

            if (state.sort === "sales") {

                sorted.sort(
                    (a, b) =>
                        Number(b.total_sales) -
                        Number(a.total_sales)
                );

            }


            renderCards(
                document.getElementById("all-products"),
                sorted,
                "No products found."
            );

        });

    }


    // Load more products

    const more = document.getElementById("load-more");

    if (more) {

        more.addEventListener("click", () => {

            state.offset += PAGE_SIZE;

            loadCatalog(false);

        });

    }
}


// ======================================================
// 17. PRODUCT DETAIL PAGE
// ======================================================

async function loadProductPage() {

    const panel = document.getElementById("product-detail");

    if (!panel) return;


    const id = new URLSearchParams(
        window.location.search
    ).get("id");


    if (!id) {

        panel.textContent =
            "No product ID was supplied. Open a product from the marketplace.";

        return;
    }


    try {

        const product = await apiGet(
            API.product(id)
        );


        document.title =
            `${safeText(product.title, "Product")} | Ye-buna`;


        const breadcrumbCategory = document.getElementById(
            "breadcrumb-category"
        );

        const breadcrumbTitle = document.getElementById(
            "breadcrumb-title"
        );

        if (breadcrumbCategory) {

            breadcrumbCategory.textContent =
                safeText(product.category);

        }

        if (breadcrumbTitle) {

            breadcrumbTitle.textContent =
                safeText(product.title);

        }


        panel.replaceChildren();


        // Product image

        const imageArea = document.createElement("div");

        imageArea.className = "detail-image-area";

        const image = document.createElement("img");

        image.className = "detail-image";

        image.src = safeText(product.image_url);

        image.alt = safeText(product.title, "Product image");

        image.onerror = () => {

            image.alt = "Product image unavailable";

        };

        imageArea.appendChild(image);


        // Product information

        const info = document.createElement("div");

        info.className = "detail-info";


        const category = document.createElement("div");

        category.className = "detail-category";

        category.textContent =
            `${safeText(product.category)} / ${safeText(product.subcategory)}`;


        const title = document.createElement("h1");

        title.textContent = safeText(product.title);


        const rating = document.createElement("div");

        rating.className = "detail-rating";

        rating.textContent =
            `★ ${Number(product.average_rating || 0).toFixed(1)} · ` +
            `${safeText(product.total_reviews, "0")} reviews`;


        const price = document.createElement("div");

        price.className = "detail-price";

        price.textContent = money(product);


        const description = document.createElement("p");

        description.className = "detail-description";

        description.textContent = safeText(product.description);


        // Product facts

        const facts = document.createElement("div");

        facts.className = "detail-facts";

        const factData = [

            ["Seller", product.creator_name],

            ["Seller rating", product.creator_rating],

            ["Country", product.country],

            ["Language", product.language],

            ["Total sales", product.total_sales],

            ["Available stock", product.stock]

        ];


        factData.forEach(([label, value]) => {

            const fact = document.createElement("div");

            fact.className = "detail-fact";

            const strong = document.createElement("strong");

            strong.textContent = safeText(value, "—");

            fact.append(
                document.createTextNode(label),
                strong
            );

            facts.appendChild(fact);

        });


        // Stock information

        const stock = document.createElement("p");

        stock.className =
            Number(product.stock) > 0
                ? "stock-in"
                : "stock-out";

        stock.textContent =
            Number(product.stock) > 0
                ? "In stock"
                : "Out of stock";


        // Product actions

        const actions = document.createElement("div");

        actions.className = "detail-actions";


        const add = document.createElement("button");

        add.className = "button button-primary";

        add.textContent = "Add to cart";

        add.disabled = Number(product.stock) <= 0;


        add.addEventListener("click", async () => {

            addLocalCartItem(product.item_id);

            await trackEvent(
                "add_to_cart",
                product.item_id
            );

            showToast("Added to your cart.");

        });


        const like = document.createElement("button");

        like.className = "button button-secondary";

        like.textContent = "♡ Save product";


        like.addEventListener("click", async () => {

            await trackEvent(
                "like",
                product.item_id
            );

            showToast("Product saved.");

        });


        actions.append(add, like);


        info.append(
            category,
            title,
            rating,
            price,
            description,
            facts,
            stock,
            actions
        );


        panel.append(
            imageArea,
            info
        );


        // Track product view

        await trackEvent(
            "view",
            product.item_id
        );


        // Load recommendations

        await loadSimilar(id);

        await loadPopular("related-popular");


    } catch (error) {

        panel.textContent =
            "This product could not be loaded. Check the product API.";

        console.error(
            "Product detail error:",
            error
        );

    }
}


// ======================================================
// 18. SIMILAR PRODUCT RECOMMENDATIONS
// ======================================================

async function loadSimilar(itemId) {

    const container = document.getElementById(
        "similar-products"
    );

    if (!container) return;


    try {

        const params = new URLSearchParams({

            top_k: "10"

        });


        const data = await apiGet(
            `${API.similar(itemId)}?${params}`
        );


        const result = normalizeList(data);


        // Remove the currently opened product.

        const filtered = result.items.filter(item => {

            return String(item.item_id) !== String(itemId);

        });


        renderCards(
            container,
            filtered,
            "No similar products were returned for this item."
        );


        console.log(
            "FAISS similar products loaded:",
            filtered.length
        );


    } catch (error) {

        renderCards(
            container,
            [],
            "Similar products could not be loaded."
        );

        console.error(
            "Similar products error:",
            error
        );

    }
}


// ======================================================
// 19. OPTIONAL USER ACTIVITY SUMMARY
// ======================================================

async function loadActivitySummary() {

    const userLabel = document.getElementById("user-label");

    if (userLabel) {

        userLabel.textContent =
            `Customer: ${getUserId()}`;

    }


    try {

        const data = await apiGet(
            `${API_BASE}/api/users/${encodeURIComponent(getUserId())}/activity-summary`
        );


        const values = {

            "views-count": data.views ?? 0,

            "likes-count": data.likes ?? 0,

            "cart-count": data.add_to_cart ?? 0,

            "purchases-count": data.purchases ?? 0

        };


        Object.entries(values).forEach(([id, value]) => {

            const element = document.getElementById(id);

            if (element) {

                element.textContent = String(value);

            }

        });


    } catch (error) {

        // This endpoint is optional and is not yet implemented
        // in the current FastAPI backend.

        console.info(
            "Activity summary endpoint is not available yet."
        );

    }
}


// ======================================================
// 20. APPLICATION INITIALIZATION
// ======================================================

async function init() {

    setupSearch();

    updateCartCount();


    const page = document.body.dataset.page;


    // --------------------------------------------------
    // HOMEPAGE
    // --------------------------------------------------

    if (page === "home") {

        const params = currentSearchParams();

        state.query = params.query;

        state.category = params.category;


        setupFilters();


        await Promise.all([

            loadPersonalized(),

            loadPopular("popular-products"),

            loadCatalog(true)

        ]);

    }


    // --------------------------------------------------
    // PRODUCT DETAIL PAGE
    // --------------------------------------------------

    else if (page === "product") {

        await loadProductPage();

    }


    // --------------------------------------------------
    // RECOMMENDATIONS PAGE
    // --------------------------------------------------

    else if (page === "recommendations") {

        await Promise.all([

            loadPersonalized(),

            loadPopular("popular-products"),

            loadActivitySummary()

        ]);

    }

}


// ======================================================
// 21. START APPLICATION
// ======================================================

document.addEventListener(
    "DOMContentLoaded",
    init
);

console.count('YE-BUNA PAGE INITIALIZED');
