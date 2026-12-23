// The Discover page: a choice searches again at once, and a name opens the details of a model.
(() => {
    const filter = document.getElementById('discover-filter');
    const results = document.getElementById('discover-results');

    filter.addEventListener('change', (event) => {
        if (event.target.type !== 'search') filter.requestSubmit();
    });
    filter.addEventListener('submit', () => {
        // Hugging Face may take a few seconds to answer.
        document.getElementById('discover-status').textContent = 'Searching…';
        results.setAttribute('aria-busy', 'true');
    });
    // Back to this page: the browser may show it as it was left.
    globalThis.addEventListener('pageshow', (event) => {
        if (event.persisted) globalThis.location.reload();
    });

    results.addEventListener('click', (event) => {
        const button = event.target.closest('button');
        if (!button) return;
        if (button.dataset.sheet) document.getElementById(button.dataset.sheet).showModal();
        else if ('close' in button.dataset) button.closest('dialog').close();
    });
})();
