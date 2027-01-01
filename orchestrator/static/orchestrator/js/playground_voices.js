// The voice of the Playground: one of the model, or a description.
(() => {
    const byId = (id) => document.getElementById(id);

    /** `chosen` gives what the menu says of the chosen model. Gives the function that shows its own choices. */
    globalThis.playgroundVoices = (chosen) => {
        const choice = byId('chat-voice');
        const groups = [...choice.querySelectorAll('optgroup')];
        const description = byId('chat-description');

        for (const example of byId('chat-descriptions').children) {
            example.addEventListener('click', () => {
                description.value = example.textContent;
                // As if it was typed: the page keeps it.
                description.dispatchEvent(new Event('input', { bubbles: true }));
            });
        }

        /** Only the voices of the chosen model. The speed is only for Kokoro. */
        return () => {
            const { voices, added, described } = chosen();
            const isShown = ({ dataset }) => (dataset.added ? dataset.added === added : dataset.voices === voices);
            const before = choice.value;
            choice.replaceChildren(choice.options[0], ...groups.filter(isShown));
            choice.value = before;
            if (choice.selectedIndex < 0) choice.value = '';
            byId('chat-speed-row').hidden = voices !== undefined;
            byId('chat-voice-row').hidden = described !== undefined;
            byId('chat-description-row').hidden = described === undefined;
        };
    };
})();
