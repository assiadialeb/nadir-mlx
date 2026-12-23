// Collapses the sidebar to its icons. Loaded in <head>, before the page is drawn: the page does not move.
(() => {
    const KEY = 'nadir-sidebar';
    const narrow = globalThis.matchMedia('(max-width: 760px)');
    let isCollapsed = false;

    function readChoice() {
        try {
            return localStorage.getItem(KEY) === 'collapsed';
        } catch {
            return isCollapsed; // Storage is blocked: the choice lasts as long as the page.
        }
    }

    function saveChoice() {
        try {
            localStorage.setItem(KEY, isCollapsed ? 'collapsed' : 'open');
        } catch {
            // Same as above.
        }
    }

    /** The address, the theme and Sign out, when the sidebar has no room for them. */
    function showMore(isShown) {
        document.querySelector('.app-foot')?.classList.toggle('app-foot--shown', isShown);
        document.querySelector('[data-side-more]')?.setAttribute('aria-expanded', isShown);
    }

    function apply() {
        const isSmall = isCollapsed || narrow.matches;
        document.documentElement.classList.toggle('side-small', isSmall);
        document.querySelector('[data-side-toggle]')?.setAttribute('aria-expanded', !isSmall);
        showMore(false);
    }

    isCollapsed = readChoice();
    apply();

    narrow.addEventListener('change', apply);
    globalThis.addEventListener('storage', (event) => {
        if (event.key !== KEY) return;
        isCollapsed = readChoice();
        apply();
    });
    document.addEventListener('DOMContentLoaded', apply);
    document.addEventListener('click', ({ target }) => {
        const more = target.closest('[data-side-more]');
        if (more) return showMore(more.getAttribute('aria-expanded') !== 'true');
        if (!target.closest('.app-foot')) showMore(false);
        if (!target.closest('[data-side-toggle]')) return undefined;
        isCollapsed = !isCollapsed;
        saveChoice();
        return apply();
    });
    document.addEventListener('keydown', (event) => {
        const more = document.querySelector('[data-side-more][aria-expanded="true"]');
        if (event.key !== 'Escape' || !more) return;
        showMore(false);
        more.focus();
    });
})();
