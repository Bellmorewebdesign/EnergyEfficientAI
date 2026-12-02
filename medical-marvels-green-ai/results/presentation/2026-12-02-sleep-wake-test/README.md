# First live sleep/wake cycle with the Atlas backup, 2 Dec 2026

Capo-Bot (fine-tuned v3, direct-first) and Atlas (gateway + backup model), from the gateway's event log:

| Event | Local time (EST) | Note |
|---|---|---|
| suspend | 18:29:07.020 | presenter-triggered, after Capo-Bot confirmed nothing was running |
| asleep | 18:29:16.009 | 9.0 s to go down (S3 deep sleep) |
| wake_packet | 18:30:14.230 | a visitor's question arrived; Atlas's backup answered it immediately and sent Wake-on-LAN |
| ready | 18:30:31.349 | Capo-Bot answering again 17.1 s after the wake packet |

The follow-up question in the same conversation was answered by Capo-Bot after it woke. Checks before the test:
mem_sleep [deep], nvidia-suspend and nvidia-resume enabled, PreserveVideoMemoryAllocations 1.
