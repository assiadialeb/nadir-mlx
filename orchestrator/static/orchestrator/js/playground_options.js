// The options of the Playground, kept from one visit to the next.
(() => {
    /** Keeps each change, then says it with `onChange`. Gives the function that puts the choices back. */
    globalThis.playgroundOptions = (user, panels, onChange) => {
        const OPTIONS = `nadir-playground-${user}`;
        const options = panels.flatMap((panel) => [...panel.querySelectorAll('input, select, textarea')]);
        // A box goes with its group: a skill and a server can have the same name.
        const optionName = (field) => (field.type === 'checkbox' ? `${field.closest('[id]').id}:${field.value}` : field.id);

        function keepOptions() {
            const values = options.map((field) => [optionName(field), field.type === 'checkbox' ? field.checked : field.value]);
            try {
                localStorage.setItem(OPTIONS, JSON.stringify(Object.fromEntries(values)));
            } catch {
                // The choices last as long as the page.
            }
        }

        function keptOptions() {
            try {
                return JSON.parse(localStorage.getItem(OPTIONS)) ?? {};
            } catch {
                return {};
            }
        }

        function restoreOptions() {
            const kept = keptOptions();
            for (const field of options) {
                const value = kept[optionName(field)];
                if (value !== undefined) restoreOption(field, value); // Otherwise, an option that is new.
            }
        }

        function restoreOption(field, value) {
            // The former default was kept as a choice. Empty means the same, or the choice of a specialized model.
            if (field.id === 'chat-length' && value === '2048') return;
            if (field.type === 'checkbox') field.checked = value === true;
            else if (typeof value === 'string') restoreValue(field, value);
        }

        function restoreValue(field, value) {
            const before = field.value;
            field.value = value;
            // A choice that is no longer in the list, or a number that is not valid.
            if (field.value !== value || !field.checkValidity()) field.value = before;
        }

        for (const panel of panels) {
            panel.addEventListener('input', () => {
                keepOptions();
                onChange();
            });
        }
        return restoreOptions;
    };
})();
