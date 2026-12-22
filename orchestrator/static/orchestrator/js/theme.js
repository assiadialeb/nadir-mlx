// Light, dark or system theme. Loaded in <head>, before the page is drawn: no flash of the other theme.
(() => {
    const KEY = 'nadir-theme';
    const CHOICES = ['light', 'dark', 'system'];
    const systemIsDark = globalThis.matchMedia('(prefers-color-scheme: dark)');
    let choice = 'system';

    function readChoice() {
        try {
            const saved = localStorage.getItem(KEY);
            return CHOICES.includes(saved) ? saved : 'system';
        } catch {
            return choice; // Storage is blocked: the choice lasts as long as the page.
        }
    }

    function saveChoice() {
        try {
            localStorage.setItem(KEY, choice);
        } catch {
            // Same as above.
        }
    }

    /** A colour of theme/tailwind.config.js, as Chart.js reads it. */
    function color(name, alpha = 1) {
        const channels = getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
        return `rgba(${channels.split(' ').join(', ')}, ${alpha})`;
    }

    function paintCharts() {
        const { Chart } = globalThis;
        if (!Chart) return;
        Chart.defaults.color = color('chart-text');
        Chart.defaults.borderColor = color('chart-axis', 0.1);
        for (const chart of Object.values(Chart.instances)) chart.update('none');
    }

    function apply() {
        const isDark = choice === 'dark' || (choice === 'system' && systemIsDark.matches);
        document.documentElement.classList.toggle('dark', isDark);
        for (const select of document.querySelectorAll('[data-theme-select]')) select.value = choice;
        paintCharts();
        // The desktop app gives its window the same theme.
        globalThis.webkit?.messageHandlers?.theme?.postMessage(choice);
    }

    globalThis.nadirTheme = { color };
    choice = readChoice();
    apply();

    systemIsDark.addEventListener('change', apply);
    globalThis.addEventListener('storage', () => {
        choice = readChoice();
        apply();
    });
    document.addEventListener('DOMContentLoaded', apply);
    document.addEventListener('change', (event) => {
        if (!event.target.matches('[data-theme-select]')) return;
        choice = event.target.value;
        saveChoice();
        apply();
    });
})();
