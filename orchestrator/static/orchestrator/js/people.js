// The People page. After a new key, reloading the page must not create another one.
(() => {
    const shown = document.querySelector('[data-new-key]');
    if (shown) history.replaceState(null, '', shown.dataset.newKey);
})();
