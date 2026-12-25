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

## End a link

Choose **End the Link** on either Mac. The helper closes its port, and the answers in progress stop. When the helper ends the link, the main Mac says that it does not answer: end the link there too.

## Security

- All the traffic between two Macs is encrypted (TLS 1.3), by cable too.
- After the link, each Mac recognizes the other one by its certificate, never by its address.
- The code is not sent on the network. After five wrong tries, it stops working.
- Without a link nor a code, nothing listens. With a link, only the helper listens, on the port 11382. `NADIR_LINK_PORT` changes it.
- The private key of a Mac is encrypted. Its password is in the Keychain.
- An assistant connected with MCP cannot link Macs.

A helper receives the questions of your users to answer them. Put it in the same place, and under the same responsibility, as the main Mac. The full reasons are in [ADR 010](https://github.com/assiadialeb/nadir-mlx/blob/main/adr/010-several-macs.md).
