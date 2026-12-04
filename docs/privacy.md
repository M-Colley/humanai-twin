# Ownership, capture and deletion

## Where data goes

| Stage | Data and control |
| --- | --- |
| Capture | The owner chooses a source. A device action takes one frame or a bounded audio clip. The VRS importer samples a bounded set of frames. The capture functions process media in memory. Imported originals remain at the source location. |
| Review | The application displays the proposed description and features. The owner can correct uncertain classifier candidates and speech, remove features, record a reaction and choose permitted uses. A participant can discard a draft. The desktop holds unsaved drafts in process memory. |
| Storage | A SQLite database holds AES-256-GCM ciphertext. A per-vault salt and scrypt with N = 131072, r = 8 and p = 1 derive the key. Each encryption receives a random nonce. An authenticated inventory links each UUID and its insertion order to the sealed record. SQLite transactions group the inventory and record changes. |
| Learning | Each purpose gets a separate in-memory index of its permitted descriptions, tags and feedback. The optional semantic encoder receives only eligible text. There is no persistent vector service or adapter checkpoint. |
| Output | An owner can inspect cited text and produce a PNG. The displayed brief and CLI JSON can disclose personal text. A generated image may reveal recognizable details. A recipient can keep an exported copy. |
| Correction and withdrawal | Edits preserve the record ID. Future CLI and desktop queries rebuild from the current vault. Revoking creation permission removes the record from creation training, eligibility and prompts. Forgetting removes it from the active records. Existing backups, external source files, exported outputs and caller-held snapshots have independent lifetimes. |
| Backup | The backup command uses SQLite's consistent snapshot API and creates a new encrypted file. Record IDs, passphrase and previously granted permissions travel with that snapshot. Restore by opening the backup as a vault. |

A personal model here consists of the owner's encrypted observations, purpose grants and reactions plus the public learning rule. The owner can reproduce the fitted model by opening the vault on another machine with the same software and optional encoder revision. A backup of the vault transfers the personal training state. The optional pretrained models can be provisioned separately.

## Threat model

The field-session command acquires bounded samples in a separate local process. The participant selects devices and starts the session. The collector reports timing gaps and releases devices before the owner chooses which descriptors to keep. The application never writes field-session media to the vault. An edited record also carries an expected prior value into the write transaction. Another editor's changed permission causes a conflict and requires a fresh review.

The vault protects the content of a closed database against a reader who lacks its passphrase. Its encrypted inventory authenticates record modification, substitution and removal. The database reveals its approximate size and record count. An attacker with a copy can try passphrases offline. A complete rollback to an authentic older snapshot is indistinguishable from a deliberate restore. Use a strong unique passphrase and store backups according to the participant's retention choice. Recovery requires the passphrase.

The operating system, device drivers, selected model files and unlocked application form part of the trusted environment. An unlocked process holds plaintext. Other applications with sufficient privileges can inspect memory, capture the screen or copy files. Python and the operating system can retain memory pages, crash dumps, clipboard contents or temporary copies. SQLite secure deletion and model reconstruction do not prove forensic erasure on an SSD. Local file modes restrict access on POSIX systems. Windows vaults inherit permissions from the containing directory. A synchronized or shared storage directory can distribute encrypted files and plaintext exports.

An observation can contain another person's words, location or identity. A low-dimensional representation can still reveal sensitive information. The software has no way to establish bystander consent from a camera frame or derive someone's felt emotion from exposure. Reactions are owner reports. In field work, establish who may be recorded and how a participant can withdraw material involving them. A field session with `--bystander-control` gives people nearby a local stop button through acquisition and private review. Pressing it discards the pending session, including observations of other people. Earlier committed observations require withdrawal through the owner. The SDK importer reads already-recorded material. [Field procedure](field.md)

## Cost of long histories

The release 0.1 vault rewrites its complete inventory on every mutation. Release 0.2 authenticates bounded segments and updates the affected pages. At 4,096 individual appends, the two versions sealed 402,866,176 and 13,602,816 inventory bytes, respectively. A separate workload exercised reopening, editing, withdrawal, retry and compaction across 32 simulated sessions. [Storage measurements and method](storage.md)

An unlocked activity session can reuse MiniLM vectors for unchanged, still-permitted text. Refreshing a revised snapshot drops obsolete text from the reusable embedding cache. Locking the desktop session clears its active model. Comparison records store the activity, purpose, winner and fingerprints of two sources. Correcting or withdrawing either source atomically removes the dependent comparison. An export checks the vault revision after generation. Published copies remain under the recipient's control. [Workflow](journey.md) · [Controlled withdrawal experiment](workflow-evaluation.md)
