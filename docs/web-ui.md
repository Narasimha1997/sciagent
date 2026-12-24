# Using the web UI

## Opening it

When the server starts, it prints a link like this:

```text
https://localhost:8765/#token=...
```

Open it and you're signed in for 7 days. If you go to `https://localhost:8765` without the token, you'll be asked to paste it.

The first time, your browser will warn that the connection isn't private. That's because the server made its own certificate. In Chrome, choose **Advanced**, then **Proceed to localhost**. In Firefox, choose **Advanced**, then **Accept the Risk and Continue**. You can avoid the warning by [using your own certificate](configuration.md#server-options).

Running it in Docker? The link is in `docker compose -f docker/compose.yaml logs server`.

## Asking a question

Type your question and press Enter. Shift+Enter starts a new line. There are three switches under the box:

- **Web search** lets the agent search the web and read papers. Searches go to public search engines, so turn it off if your question is confidential.
- **Strict checks** accepts an answer only if every claim passes an automated check. Many reasonable answers don't, so expect more unfinished runs.
- **Use earlier answers** gives the agent your last three questions and answers from this session. Files are always available, but variables from earlier runs are not.

While it works, you can open any step to see the code, search or passage behind it. **Stop** ends the run for good.

It's fine to close the tab. The run carries on, and you'll find it there when you come back.

## Adding files

Click **Add files**, or drag them onto the page. They stay with the session, so later questions can use them too. It helps to mention the file by name in your question.

You can add PNG, PDF, NPY, CSV, TXT, JSON, MD and PY files, up to 20 MB each and 50 MB per session.

## Reading an answer

The line at the top tells you how it went:

| Message | Meaning |
| --- | --- |
| All claims passed automated checks | Every listed claim was checked |
| 4 of 8 claims passed automated checks | The other four couldn't be confirmed. They may still be right. |
| Partly answered | The run hit a limit or some results are missing. The message says which. |
| The run failed | Something went wrong. If there was a draft, it's shown. |

Open **Claims** to see how each one did, and **Sources** for the pages behind them:

- **Checked:** the whole claim passed.
- **Partly checked:** a calculation, number or quote inside the sentence was confirmed, and the note below the claim says which. Read the sentence yourself, because a correct number can still be described wrongly.
- **Not checked:** nothing could be confirmed. That doesn't mean it's wrong.

If most claims are too loosely worded to check, the agent may be asked once to restate its results as the code printed them. You'll see that as a **Review** step marked "Needs changes".

Plots and other files the agent made are inside the steps.

If runs often stop at a limit, you can [raise it](configuration.md#run-limits).

## Sessions

Each session keeps its own questions and files, and runs one question at a time. You can rename or delete a session at the top of the page. Deleting removes its answers, uploads and plots permanently.

If the server crashes during a run, a **Resume** button appears once it's back. The time in between counts toward the run's time limit.
