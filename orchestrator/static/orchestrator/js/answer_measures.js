// What an answer took, in words.
(() => {
    // Each measure is only shown when it is known.
    const MEASURES = {
        seconds: (done) => `Took ${done.seconds} s`,
        width: (done) => `${done.width} × ${done.height}`,
        sound_seconds: (done) => `${done.sound_seconds} s of sound`,
        first_token_ms: (done) => `First token ${(done.first_token_ms / 1000).toFixed(2)} s`,
        tokens_per_second: (done) => `${done.tokens_per_second} tokens/s`,
        tokens: (done) => `${done.tokens} tokens`,
        reused_tokens: (done) => `${done.reused_tokens} of ${done.prompt_tokens} prompt tokens reused`,
        cost: inMoney,
    };

    /** As on the page of the prices, but a very small cost keeps its digits. */
    function inMoney({ cost, currency }) {
        const digits = cost > 0 && cost < 0.01 ? { maximumSignificantDigits: 2 } : {};
        return new Intl.NumberFormat('en', { style: 'currency', currency, ...digits }).format(cost);
    }

    globalThis.answerMeasures = (done) => {
        const parts = Object.keys(MEASURES).filter((name) => done[name] !== undefined).map((name) => MEASURES[name](done));
        if (done.is_cut) parts.push('cut at the maximum length');
        return parts.join(' · ');
    };
})();
