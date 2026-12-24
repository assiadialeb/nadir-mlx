# People, groups and keys

Give a key to each person and each app, and choose the models that they can use. If you are alone on your Mac, you do not need this page: your own key keeps every model.

A person has no password and no account in the Nadir pages. They have keys, for their apps.

## Add a person

1. In **Settings**, create the key for your apps, if there is none. This key is the administrator's: it opens every model. Without it, Nadir could not tell people apart, so nobody can be added.
2. In **Settings**, open **People**.
3. **Add a Group**, and choose its models. A group is a team, for example "Support".
4. **Add a Person**. Choose their groups. For an app that several people share, such as Open WebUI, choose **An app**.
5. Open the line of the person, write a name for the key, for example "Laptop", and select **Create a Key**.
6. Copy the key and give it to the person. Nadir shows it once: it keeps only a fingerprint, from which the key cannot be found.

The person uses it as any API key, with the address of the gateway:

```bash
curl http://127.0.0.1:11380/v1/models -H "Authorization: Bearer nadir-p-…"
```

Give one key to each computer or app. To replace a lost key, remove only that one.

## Give a model to a team

Open the line of the group in **People**, choose the models, then **Save**. The next request uses the change: nothing restarts.

- Each name is a choice of its own: the names of a model, and each [specialized model](specialized-models.md). You can give `support` and not the model behind it.
- A person has the models of all their groups. Without a group, they have none.
- If you rename a model, choose its new name in the groups. The old name stays in the list, with a note, until you remove it.

The lists of models show only what the key can use. A model that is not allowed gives the same answer as a model that does not exist, and does not start.

## The main group

A person can be in several groups. One of them is their main group: what they use is counted for it, in [Usage](usage.md). It does not change their models.

## Stop the access of a person

| Button | Result |
|---|---|
| **Remove**, beside a key | This key is refused from the next request. The other keys work |
| **Suspend** | All the keys of the person are refused, until **Give Access Back** |
| **Remove**, below the person | The keys, the files and the overnight jobs of the person are deleted |

An answer that has already started is not cut.

**Changes**, at the bottom of the page, shows who changed what and when. The names of the people removed stay there.

You cannot remove the key of the gateway while there are people. If it is missing anyway, the gateway refuses every request.

## Files, overnight jobs and images

Each person sees only the files, the [overnight jobs](gateway-runbooks/batch.md) and the images that they made. This is true for the administrator's key too: it does not open the files of others. What existed before the first person belongs to the administrator.

An overnight job runs with the rights that the person has at that time. If you suspend them, or remove the model from their groups, its requests are refused.

!!! note "An image of a person needs their key"
    The link of an image made with the key of a person opens only with a key of this person. An app that shows the link in a page cannot send it: ask for `"response_format": "b64_json"` in this app. Images made with the administrator's key open with the link alone, as before.

## What stays with the administrator

The Playground and the [MCP server](mcp.md) use the administrator's key, so they have every model. People are managed only in the pages: MCP has no tool for them.

[Protection rules](protection-rules.md) follow the model, not the person.
