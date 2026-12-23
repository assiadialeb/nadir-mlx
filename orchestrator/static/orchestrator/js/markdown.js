// Shows the Markdown of a model. Text only ever goes through textContent: HTML in an answer
// is displayed, never run, and links are not clickable.
(() => {
    const FENCE = /^\s*(`{3,}|~{3,})/;
    const HEADING = /^#{1,6}\s+(.*)$/;
    const ITEM = /^(\s*)(?:[-*+]|(\d+)[.)])\s+(.*)$/;
    const RULE = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/;
    const TABLE_RULE = /^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$/;
    const INLINE = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\s][^*\n]*\*)/;

    function element(name, text) {
        const node = document.createElement(name);
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function inline(node, text) {
        for (const part of text.split(INLINE)) {
            if (!INLINE.test(part)) node.append(part);
            else if (part.startsWith('`')) node.append(element('code', part.slice(1, -1)));
            else if (part.startsWith('**')) node.append(element('strong', part.slice(2, -2)));
            else node.append(element('em', part.slice(1, -1)));
        }
        return node;
    }

    // Each reader takes lines from the start of the list, and returns what to show or null.

    function code(lines) {
        const fence = FENCE.exec(lines[0])?.[1];
        if (!fence) return null;
        lines.shift();
        const end = lines.findIndex((line) => line.trim().startsWith(fence));
        // Without an end, the model is still writing.
        const content = lines.splice(0, end < 0 ? lines.length : end + 1);
        if (end >= 0) content.pop();
        const block = element('pre');
        block.append(element('code', content.join('\n')));
        return block;
    }

    function heading(lines) {
        const text = HEADING.exec(lines[0])?.[1];
        if (text === undefined) return null;
        lines.shift();
        return inline(element('h3'), text);
    }

    function rule(lines) {
        if (!RULE.test(lines[0])) return null;
        lines.shift();
        return element('hr');
    }

    /** An item goes on with the list when it is deeper, or at the same level and of the same kind. */
    function goesOn(item, first) {
        if (!item || item[1].length < first[1].length) return false;
        return item[1].length > first[1].length || (item[2] === undefined) === (first[2] === undefined);
    }

    function list(lines) {
        const first = ITEM.exec(lines[0]);
        if (!first) return null;
        const isNumbered = first[2] !== undefined;
        const block = element(isNumbered ? 'ol' : 'ul');
        if (isNumbered) block.start = Number(first[2]);
        while (lines.length) {
            const item = ITEM.exec(lines[0]);
            if (!goesOn(item, first)) break;
            if (item[1].length > first[1].length && block.lastChild) {
                block.lastChild.append(list(lines));
                continue;
            }
            lines.shift();
            block.append(inline(element('li'), item[3]));
        }
        return block;
    }

    const cells = (line) => line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((cell) => cell.trim());

    function row(line, name) {
        const node = element('tr');
        for (const cell of cells(line)) node.append(inline(element(name), cell));
        return node;
    }

    function table(lines) {
        if (!lines[0].includes('|') || !lines[1]?.includes('-') || !TABLE_RULE.test(lines[1])) return null;
        const block = element('table');
        block.append(row(lines.shift(), 'th'));
        lines.shift();
        while (lines[0]?.includes('|')) block.append(row(lines.shift(), 'td'));
        return block;
    }

    const SPECIAL = [code, heading, rule, list, table];

    function paragraph(lines) {
        const text = [lines.shift()];
        while (lines[0]?.trim() && ![FENCE, HEADING, RULE, ITEM].some((start) => start.test(lines[0]))) {
            text.push(lines.shift());
        }
        return inline(element('p'), text.join('\n'));
    }

    globalThis.renderMarkdown = (text) => {
        const lines = text.split('\n');
        const blocks = [];
        while (lines.length) {
            if (!lines[0].trim()) {
                lines.shift();
                continue;
            }
            let block = null;
            for (const read of SPECIAL) block ??= read(lines);
            blocks.push(block ?? paragraph(lines));
        }
        return blocks;
    };
})();
