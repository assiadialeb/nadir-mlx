// The summary of a conversation, as the page shows it: written by the model, then read and corrected by the user.
(() => {
    function add(parent, name, className, content) {
        const node = document.createElement(name);
        if (className) node.className = className;
        if (content !== undefined) node.textContent = content;
        parent.append(node);
        return node;
    }

    function addButton(parent, label, className, act) {
        const button = add(parent, 'button', className, label);
        button.type = 'button';
        button.addEventListener('click', act);
        return button;
    }

    /** Correct the text in its place. `save` receives the new one. */
    function edit(card, body, item) {
        const form = document.createElement('div');
        form.className = 'space-y-2';
        form.dataset.summaryActions = '';
        const field = add(form, 'textarea', 'field w-full');
        field.setAttribute('aria-label', 'Summary');
        field.rows = 10;
        field.value = item.text;
        const buttons = add(form, 'div', 'flex gap-2');
        function close() {
            form.remove();
            body.hidden = false;
            card.actions.hidden = false;
            card.actions.querySelector('button').focus();
        }
        addButton(buttons, 'Save', 'btn btn--main', () => {
            // Without a text, the model would lose the start of the conversation.
            if (!field.value.trim()) return field.focus();
            item.text = field.value.trim();
            card.write(item.text);
            close();
        });
        addButton(buttons, 'Cancel', 'btn', close);
        body.hidden = true;
        card.actions.hidden = true;
        body.after(form);
        field.focus();
    }

    /** The place of a summary, while the model writes it. */
    globalThis.summaryCard = (parent, why) => {
        const node = add(parent, 'section', 'card p-4 space-y-2');
        node.setAttribute('aria-label', 'Summary');
        const title = add(node, 'p', 'text-sm font-semibold', 'Writing a summary…');
        const help = add(node, 'p', 'text-xs text-slate-500', why);
        const body = add(node, 'div', 'chat-text');
        const actions = add(node, 'div', 'flex gap-2');
        actions.dataset.summaryActions = '';
        const card = {
            node,
            actions,
            write: (text) => body.replaceChildren(...globalThis.renderMarkdown(text)),
            /** The model now reads `item.text` in place of the former messages. */
            finish(item, isShortened) {
                title.textContent = 'Summary of the messages above';
                help.textContent = `${why} From now on, the model reads this summary in place of those messages. A summary loses details: read it, and correct it if needed.`
                    + (isShortened ? ' Some messages were too long: the model did not read them entirely.' : '');
                card.write(item.text);
                addButton(actions, 'Edit Summary', 'btn', () => edit(card, body, item));
            },
        };
        return card;
    };

    /** Put aside everything shown before `next`, or all of it: still there to read, but no longer for the model. */
    globalThis.foldFormer = (list, next, card) => {
        const former = [];
        for (const node of list.children) {
            if (node === next) break;
            if (node !== card.node) former.push(node);
        }
        const box = document.createElement('details');
        add(box, 'summary', 'text-xs text-slate-500', 'Summarized messages: the model no longer reads them');
        const inside = add(box, 'div', 'space-y-5');
        inside.style.paddingTop = '12px';
        inside.append(...former);
        // A former summary is part of the new one: a correction there would change nothing.
        for (const old of inside.querySelectorAll('[data-summary-actions]')) old.remove();
        for (const text of inside.querySelectorAll('.chat-text')) text.hidden = false;
        list.insertBefore(box, next);
        list.insertBefore(card.node, next);
    };
})();
