/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the Elastic License
 * 2.0; you may not use this file except in compliance with the Elastic License
 * 2.0.
 */

package org.elasticsearch.xpack.esql.plugin;

import org.elasticsearch.compute.lucene.IndexedByShardId;
import org.elasticsearch.core.Releasable;

import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Retains {@link AcquiredSearchContexts} beyond the lifetime of the initial distributed query so a follow-up fetch
 * phase can revisit the original shard owners.
 * <p>
 * During the initial query, the data-node handler calls {@link #register} to place the session's search contexts into this registry,
 * receiving a {@link Registration} in return. While the registration is open, concurrent fetch requests can call {@link #acquire} to
 * obtain a {@link Lease} that grants access to the same search contexts. When the query task completes (or an explicit release request
 * arrives from the coordinating node), the registration is closed — preventing new leases — but any already-acquired leases remain
 * valid until they are individually closed. The underlying search contexts are released only when all outstanding handles (registration
 * and leases) have been closed.
 * <p>
 * Both {@link Registration} and {@link Lease} extend {@link Handle}, a {@link Releasable} that holds a reference to the session's
 * search contexts and decrements the entry's reference count on close. They differ only in semantics: a Registration is the single
 * owner that controls whether the session is discoverable for new leases, while Leases are short-lived borrowers (zero or more per
 * session) that keep the contexts alive for the duration of a fetch phase.
 */
final class RetainedSearchContextsRegistry {
    private final Map<String, Entry> entriesBySessionId = new HashMap<>();

    synchronized Registration register(String sessionId, AcquiredSearchContexts searchContexts) {
        if (entriesBySessionId.containsKey(sessionId)) {
            throw new IllegalStateException("search contexts already retained for session [" + sessionId + "]");
        }
        Entry entry = new Entry(searchContexts);
        entriesBySessionId.put(sessionId, entry);
        return new Registration(sessionId, searchContexts.globalView(), () -> releaseRegistration(sessionId, entry));
    }

    synchronized Lease acquire(String sessionId) {
        Entry entry = entriesBySessionId.get(sessionId);
        if (entry == null || entry.registrationOpen == false) {
            throw new IllegalStateException("no retained search contexts for session [" + sessionId + "]");
        }
        entry.refCount++;
        return new Lease(sessionId, entry.searchContexts.globalView(), () -> releaseLease(sessionId, entry));
    }

    synchronized int retainedSessions() {
        return entriesBySessionId.size();
    }

    synchronized boolean isRegistrationOpen(String sessionId) {
        Entry entry = entriesBySessionId.get(sessionId);
        return entry != null && entry.registrationOpen;
    }

    synchronized void closeRegistration(String sessionId) {
        Entry entry = entriesBySessionId.get(sessionId);
        if (entry != null) {
            releaseRegistration(sessionId, entry);
        }
    }

    private synchronized void releaseRegistration(String sessionId, Entry entry) {
        if (entry.registrationOpen == false) {
            return;
        }
        entry.registrationOpen = false;
        releaseRef(sessionId, entry);
    }

    private synchronized void releaseLease(String sessionId, Entry entry) {
        releaseRef(sessionId, entry);
    }

    private synchronized void releaseRef(String sessionId, Entry entry) {
        entry.refCount--;
        if (entry.refCount < 0) {
            throw new IllegalStateException("reference count underflow for retained session [" + sessionId + "]");
        }
        if (entry.refCount == 0) {
            entriesBySessionId.remove(sessionId, entry);
            entry.searchContexts.close();
        }
    }

    private static final class Entry {
        private final AcquiredSearchContexts searchContexts;
        private int refCount = 1;
        private boolean registrationOpen = true;

        private Entry(AcquiredSearchContexts searchContexts) {
            this.searchContexts = searchContexts;
        }
    }

    abstract static sealed class Handle implements Releasable permits Registration, Lease {
        private final String sessionId;
        private final IndexedByShardId<ComputeSearchContext> searchContexts;
        private final Runnable onClose;
        private final AtomicBoolean closed = new AtomicBoolean();

        private Handle(String sessionId, IndexedByShardId<ComputeSearchContext> searchContexts, Runnable onClose) {
            this.sessionId = sessionId;
            this.searchContexts = searchContexts;
            this.onClose = onClose;
        }

        String sessionId() {
            return sessionId;
        }

        IndexedByShardId<ComputeSearchContext> searchContexts() {
            return searchContexts;
        }

        @Override
        public void close() {
            if (closed.compareAndSet(false, true)) {
                onClose.run();
            }
        }
    }

    static final class Registration extends Handle {
        private Registration(String sessionId, IndexedByShardId<ComputeSearchContext> searchContexts, Runnable onClose) {
            super(sessionId, searchContexts, onClose);
        }
    }

    static final class Lease extends Handle {
        private Lease(String sessionId, IndexedByShardId<ComputeSearchContext> searchContexts, Runnable onClose) {
            super(sessionId, searchContexts, onClose);
        }
    }
}
