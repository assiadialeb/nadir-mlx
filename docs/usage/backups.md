# Backups

**Settings > Backups** saves Nadir in one file, and imports it again on the same Mac or on another one.

## Schedule

Nadir makes a backup every day at 3:00 and keeps the last 14. You can change:

- the folder. The first one is on the disk of Nadir: choose another disk or a shared folder, or a lost disk takes the backups with it;
- how often: never, every hour, every day or every Sunday;
- the time;
- how many backups to keep. Nadir only removes its own ones, never those of another Mac.

If the Mac is off at that time, the backup is made when Nadir is back. Nadir reads each backup again before it removes an older one. If a backup fails, every page says why, and Nadir tries again.

## What a backup contains

| In the backup | Not in the backup |
|---|---|
| People, groups and their keys (as fingerprints) | Models |
| Prices, budgets and usage | Keys kept in the Keychain |
| Settings, names and options of the models | Files of the overnight jobs |
| Protection rules, skills and benchmarks | |

A backup is one `.nadirbackup` file. It is not encrypted: keep it on an encrypted disk.

## Import

Choose a backup in the list, or **Import a File…**. Nadir checks it and shows its date, its version, and how many people, keys and models it holds. Nothing has changed yet.

**Import and Restart** replaces everything that Nadir has now:

1. Nadir brings the content of the backup up to date.
2. The models stop, and Nadir makes a backup of its present state. To undo the import, import this one.
3. Nadir restarts with the content of the backup. Your apps get no answer for a moment.

If a step fails, or if the power is cut, Nadir keeps its present state or finishes the import at the next start.

A backup made by a newer version of Nadir is refused: update Nadir first. Only import a backup that you trust: it chooses the programs that the Playground can start.

## Move to another Mac

Install Nadir on the new Mac, then import the backup. The keys of your people work without a change. The page then lists what is left to do:

- download the missing models again;
- enter the keys that were in the Keychain of the other Mac;
- check the addresses of this Mac in **Settings**: your apps must use them.

To use both Macs at the same time, do not import a backup: [link them](several-macs.md).

The new Mac keeps its own models folder, and its own gateway, assistant and Hugging Face keys when it has them.

## With PostgreSQL

Nadir makes no backup of a PostgreSQL database. Use its tools, for example `pg_dump`.
