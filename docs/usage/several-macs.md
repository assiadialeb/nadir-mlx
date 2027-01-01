# Several Macs

One Nadir is the **main** one. Your apps, your users, their keys and the usage stay there. The other Macs are **helpers**: they run models for it.

## Link a Mac

1. On the main Mac, open **Settings**, then **Other Macs**, and choose **Show a Code**. The code works once, for five minutes.
2. On the other Mac, open the same page. Write the address of the main Mac and the code.
3. On the main Mac, check the name and the address of the other one, then choose **Accept**.

macOS can ask two questions: to accept incoming connections, and to find devices on your local network. Allow both.

- A helper has one main Mac, and cannot have helpers.
- With the same link number, two versions of Nadir work together. Otherwise, the page says which Mac to update.
- A backup does not contain the links. After an import, link the Macs again.

## Use the models of a helper

Nothing changes in your apps: same address, same keys. The models of the helpers join those of the main Mac, and the **Macs** page shows the state of each one.

- **A model that only a helper has** is closed to all the groups. Open it for a group in **Settings**, then **People**, like any other. Its protection rules and its price are also chosen on the main Mac.
- **Its names and its instructions** are kept on the helper, with its settings. So are its specialized models. The text of the [skills](specialized-models.md#add-skills) comes from the main Mac, which also runs their [tools](specialized-models.md#add-tools). You can change them from the main Mac, with the permission of the helper.
- **A model on several Macs** has one line in the list, and one group of settings: see [One model on several Macs](#one-model-on-several-macs).
- **The same name for two different models**: the first Mac keeps it. The other model is not used, and the page says what differs. Rename it, or give both the same files and settings.

When several Macs have the same model, Nadir chooses for each request:

1. a Mac that has the model ready, before one that must load it;
2. the Mac that knows this conversation, if it has a free place;
3. the Mac that answered the fastest with as many requests at once.

A slow Mac therefore works when the fast one is busy. When all are full, the requests wait in one queue, with the limits of each Mac.

A model that sleeps on a helper wakes with the first question. The helper keeps its own page and its own address: the questions of both sides wait in the same queue.

The usage is counted once, on the main Mac. The helper writes nothing about these questions, and the created images are kept on the main Mac. Your apps never see which Mac answers.

A long conversation is not summarized when only a helper has the model.

## Manage the models of a helper

You can install, start, stop, set and delete the models of a helper from the main Mac. The helper decides:

1. On the helper, open **Settings**, then **Other Macs**.
2. Turn on **Let the main Mac manage my models**. It is off by default, and you can turn it off at any time.

On the main Mac, **Models** shows the models of every Mac. Under the name, an icon and a text say where the model is:

- **Only on** a Mac: no other one has this model. If this Mac does not answer, the model is **Not available**.
- **2×** and the names of the Macs: they share the requests for this model.
- **On** a Mac: another model has the same name, and they are not the same.

To install a model on a helper, open **Discover** and choose the Mac in **Install on**. The page then says whether each model fits the memory and the free disk of this Mac. Choose **Get**: the helper downloads the model itself, with its own Hugging Face key if it needs one. **Models** shows the progress, and **Discover** shows why a download stopped. When it ends, the model is in the list, off. If another Mac already has this model, the new one takes its settings. Otherwise, choose its **Options…**. Then start it. Open it for your groups in **Settings**, then **People**.

To change its settings, select it, then choose **Options…**. The helper checks them, and applies them. **Direct access**, **Allow the code of the model** and **Summarize long conversations** are only on the page of the helper.

**When not in use** works like for a model of the main Mac: the change is made on the helper, and nothing restarts. **What it can do** shows the checks that the helper made, and **Check Now** asks it for new ones. **Try in Playground** and **Connect an App…** work too.

**Specialized models…** changes their names and instructions on the helper. The protection rules that you chose on the main Mac stay, even with a new name. The log, the technical details, the speed tests and the network options are only on the page of the helper.

To delete a model, select it, then choose **Delete…**. The window names the Mac: the files are deleted there.

## One model on several Macs

A model that has the same files on several Macs is one line in **Models**. Its state says how many Macs run it, for example **Running on 1 of 2**. The switch of the line turns it on or off on every Mac that you can manage.

Change its options once: the other Macs receive them, and restart the model if they must. A Mac that was off receives them when it comes back, and answers no question for this model before that.

Select the model to see **Where it runs**:

- Each Mac has its state and its own switch.
- **Its Own Options…** changes what depends on the memory of this Mac: requests at the same time, memory of the conversations, model that helps to answer faster.
- **Delete…** deletes the files on this Mac only.
- **Add to** a Mac opens **Discover** to install the model there.

If somebody changes the options on the helper itself, the main Mac does not replace them. The model is not used there, and the page says what differs. Choose **Use the Same Settings** to give it those of the model again. The page also says when a Mac refuses the settings, or does not let the main Mac manage its models: in this last case, change them on its own page.

## One model shared between several Macs

A model that is too large for the main Mac alone can run on several Macs together. Nadir chooses between two ways:

| | By layers | Inside the layers |
|---|---|---|
| **How** | Each Mac keeps some of the layers, and they work one after the other | Each Mac keeps half of every layer, and they work at the same time |
| **Macs** | Two or more, even different ones | Two, with the same chip |
| **Link** | Any network, a cable is better | [The direct cable](#the-direct-cable), with RDMA (experimental) |
| **Files on each helper** | Only its part | The whole model |
| **What it gives** | The model runs, but not faster | The model runs, and each answer can be faster |

1. Install the model on the main Mac, from **Discover**.
2. On the main Mac, select the model in **Models**. If the Macs are enough together, the page says so. Choose **Share Between Macs…**, or turn on the model.
3. The window shows the part that Nadir gives to each Mac, and says when the link between them is slow. If a helper has files to download, it says how much. Choose **Share and Start**, or **Download and Share**.

Your apps then use it like the other models, with the same address, key and name. A shared model reads text only. The page of the model shows what each Mac does, and **Stop sharing…** makes it again what it was.

- By layers, each helper downloads only the files that hold its part, from Hugging Face, with its own key. The model starts by itself when they are there, unless **When not in use** is **Manual**. If the download fails, the page of the model says why. **Download Its Part** tries again.
- On a helper, these files are under **Shared with other Macs**. They are not a model of this Mac: only the shared model uses them. **Delete…** gives the disk space back.
- Nadir keeps the same parts as the last time when they still fit, to download nothing again. If other parts are needed, the window says what they download before you choose.
- If you did not install the model from **Discover**, Nadir does not know where to find it: install it on the helper too.
- If the page says that the Macs can run it when their other models are off, turn those off first.
- Nadir cannot share every kind of model. It can for DeepSeek, GLM-4, the large Qwen3 and Qwen3.5 to 3.8, Mistral 4, MiniMax M3 and Muse Spark. It cannot yet for Qwen4, Gemma 4 and gpt-oss.
- If a helper stops, the answers in progress end with an error, and the model waits for this Mac. It then starts again by itself, unless **When not in use** is **Manual**.
- All the Macs need the same version of Nadir, and each helper must let the main Mac manage its models.
- A Thunderbolt cable is the best link. Wi-Fi, a USB 2 cable or a slow Ethernet network make the answers slower.

### The direct cable

Two Macs with the same chip can work together on each layer, when a Thunderbolt cable with RDMA links them. It is faster than one Mac after the other.

!!! warning "Experimental"
    The direct cable was not yet tried with a large model on two identical Macs. It is off by default, and sharing by layers does not need it.

**This cable is not encrypted.** Allow it only if you see both ends of it.

1. On each Mac, open **Settings**, then **Other Macs**, and turn on **Direct cable**. It is off by default.
2. If something is missing, the page says what, and on which Mac.

Nadir then uses the cable by itself, when both Macs have the same chip, it makes the model faster and half of the model fits on each Mac. If not, it shares the model by layers, as described above. The window says which one it is.

To prepare a Mac:

- **RDMA is off in macOS**: start the Mac in recovery mode, open **Terminal** and type `rdma_ctl enable`. It needs macOS 26.2 or later, on both Macs.
- **No Thunderbolt cable to another Mac**: use a Thunderbolt cable between two Thunderbolt 5 ports. A charging cable does not work.
- **The port of the cable has no address**: macOS keeps it in the Thunderbolt bridge. Take it out, and give it an address. For the port `en3`, on the first Mac:

    ```bash
    sudo ifconfig bridge0 deletem en3 && sudo ifconfig en3 inet 10.97.0.1 netmask 255.255.255.252
    ```

    On the other Mac, use `10.97.0.2`. Do it again when a Mac restarts.

If you turn it off, a model that runs keeps the cable until it stops.

## See what each Mac does

When a Mac is linked, **Macs** is in the sidebar. For each Mac, it shows the requests in progress, the memory that its models need, its version of Nadir, and its models.

In **Usage**, choose a Mac in the menus to see what it did. A Mac that was unlinked is with the **Removed Macs**.

## When a Mac stops

The main Mac asks each helper how it is every two seconds.

- **A helper refuses the connection**: the next requests go to the other Macs at once.
- **A helper says nothing** (asleep, or no network): it is left after two questions without an answer, in less than ten seconds.
- **A request without a first word** goes to another Mac that has the model, once. It is counted once. If no other Mac is ready, the main Mac wakes its own model, when it can.
- **An answer that has started** ends with an error. Your app can ask again.
- **The helper comes back**: it receives requests again, without any action.
- **The address of a helper changes**, for example with a cable that was unplugged: the main Mac tries the other addresses that the helper gave, then its local name. It uses the fastest one, returns to the cable when it is back, and only a Mac with the certificate of the link.

Keep the helpers awake: in **System Settings**, prevent the automatic sleep. If the main Mac stops, everything stops.

## Update a Mac

1. In **Macs**, choose **Put Aside** for the helper. It finishes its requests, and receives no new one.
2. When the page says that you can, update Nadir there.
3. Choose **Use Again**.

A model that only this helper has is not available in the meantime.

## End a link

Choose **End the Link…** on either Mac, then confirm. The helper closes its port, and the answers in progress stop. When the helper ends the link, the main Mac says that it does not answer: end the link there too.

## Security

- All the traffic between two Macs is encrypted (TLS 1.3), by cable too. The only exception is the direct cable, that you allow on each Mac.
- After the link, each Mac recognizes the other one by its certificate, never by its address.
- The code is not sent on the network. After five wrong tries, it stops working.
- Without a link nor a code, nothing listens. With a link, only the helper listens, on the port 11382. `NADIR_LINK_PORT` changes it.
- The private key of a Mac is encrypted. Its password is in the Keychain.
- An assistant connected with MCP cannot link Macs, nor let the main Mac manage a helper.
- The main Mac changes nothing on a helper without its permission. With it, it can only install, start, stop, check, set and delete models, and change their specialized names: it sends no command and no path. Each Mac keeps its own Hugging Face key. It can never open a model to the network, nor allow the code of a model.

A helper receives the questions of your users to answer them. Put it in the same place, and under the same responsibility, as the main Mac. The full reasons are in [ADR 010](https://github.com/assiadialeb/nadir-mlx/blob/main/adr/010-several-macs.md).
