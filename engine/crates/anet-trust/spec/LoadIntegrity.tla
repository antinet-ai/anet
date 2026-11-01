---------------------------- MODULE LoadIntegrity ----------------------------
(***************************************************************************)
(* How anet-trust hands a bundle file to a loader on Linux, following      *)
(* verify_bundle_file in src/store.rs: copy the stored file into a memfd,  *)
(* seal it, hash the sealed copy, then let the loader read the copy twice  *)
(* through /proc/self/fd/N, because the runtime opens a model once for its   *)
(* metadata and once for its tensors. An attacker running as the engine's *)
(* own account may act between any two steps: rewrite the stored file,    *)
(* write the memfd through /proc/<pid>/fd, or map it shared and writable.  *)
(*                                                                         *)
(* Kernel behaviour assumed, from F_ADD_SEALS(2const) and confirmed on     *)
(* Linux 6.12: seals belong to the inode, so they cover every descriptor   *)
(* and path; adding F_SEAL_WRITE fails with EBUSY while a shared writable  *)
(* mapping exists, and afterwards nothing can write the file or map it     *)
(* writable; F_SEAL_FUTURE_WRITE lets mappings made before it keep         *)
(* writing. Not modelled: ptrace of the engine, SHA-256 collisions, and    *)
(* kernel or the runtime bugs. A digest check passes exactly when the hashed *)
(* contents are the signed ones. Every bundle file gets its own memfd, so  *)
(* one file stands for all of them.                                        *)
(*                                                                         *)
(* Setting SealWithFutureWrite or HashBeforeSeal to TRUE makes TLC report  *)
(* an attack, which shows the check is able to find one. Run with          *)
(*   java -cp tla2tools.jar tlc2.TLC -config LoadIntegrity.cfg LoadIntegrity *)
(***************************************************************************)
EXTENDS Naturals, Sequences

CONSTANTS SealWithFutureWrite, HashBeforeSeal

Signed == "signed"
Tampered == "tampered"
Missing == "missing"
Empty == "empty"
FileContents == {Signed, Tampered}
CopyContents == FileContents \cup {Missing, Empty}

Steps ==
    IF HashBeforeSeal
    THEN <<"create", "copy_and_hash", "check", "seal", "load", "load">>
    ELSE <<"create", "copy", "seal", "hash", "check", "load", "load">>

VARIABLES
    storedContents,
    copyContents,
    copyWriteSealed,
    copyFutureWriteSealed,
    attackerHasWritableMapping,
    hashedContents,
    loaderReads,
    engineStep,
    engineRefused

vars ==
    <<storedContents, copyContents, copyWriteSealed, copyFutureWriteSealed,
      attackerHasWritableMapping, hashedContents, loaderReads, engineStep,
      engineRefused>>

TypeOK ==
    /\ storedContents \in FileContents
    /\ copyContents \in CopyContents
    /\ copyWriteSealed \in BOOLEAN
    /\ copyFutureWriteSealed \in BOOLEAN
    /\ attackerHasWritableMapping \in BOOLEAN
    /\ hashedContents \in CopyContents
    /\ Len(loaderReads) <= 2
    /\ \A read \in 1..Len(loaderReads) : loaderReads[read] \in CopyContents
    /\ engineStep \in 1..(Len(Steps) + 1)
    /\ engineRefused \in BOOLEAN

LoaderReadsOnlySignedContents ==
    \A read \in 1..Len(loaderReads) : loaderReads[read] = Signed

Init ==
    /\ storedContents = Signed
    /\ copyContents = Missing
    /\ copyWriteSealed = FALSE
    /\ copyFutureWriteSealed = FALSE
    /\ attackerHasWritableMapping = FALSE
    /\ hashedContents = Missing
    /\ loaderReads = <<>>
    /\ engineStep = 1
    /\ engineRefused = FALSE

EngineRunning == ~engineRefused /\ engineStep <= Len(Steps)

CurrentStep == Steps[engineStep]

Advance == engineStep' = engineStep + 1

CreateCopy ==
    /\ CurrentStep = "create"
    /\ copyContents' = Empty
    /\ Advance
    /\ UNCHANGED <<storedContents, copyWriteSealed, copyFutureWriteSealed,
                   attackerHasWritableMapping, hashedContents, loaderReads,
                   engineRefused>>

CopyStoredFile ==
    /\ CurrentStep = "copy"
    /\ copyContents' = storedContents
    /\ Advance
    /\ UNCHANGED <<storedContents, copyWriteSealed, copyFutureWriteSealed,
                   attackerHasWritableMapping, hashedContents, loaderReads,
                   engineRefused>>

CopyAndHashTogether ==
    /\ CurrentStep = "copy_and_hash"
    /\ copyContents' = storedContents
    /\ hashedContents' = storedContents
    /\ Advance
    /\ UNCHANGED <<storedContents, copyWriteSealed, copyFutureWriteSealed,
                   attackerHasWritableMapping, loaderReads, engineRefused>>

SealCopy ==
    /\ CurrentStep = "seal"
    /\ IF SealWithFutureWrite
       THEN /\ copyFutureWriteSealed' = TRUE
            /\ Advance
            /\ UNCHANGED <<copyWriteSealed, engineRefused>>
       ELSE IF attackerHasWritableMapping
            THEN /\ engineRefused' = TRUE
                 /\ UNCHANGED <<copyWriteSealed, copyFutureWriteSealed, engineStep>>
            ELSE /\ copyWriteSealed' = TRUE
                 /\ Advance
                 /\ UNCHANGED <<copyFutureWriteSealed, engineRefused>>
    /\ UNCHANGED <<storedContents, copyContents, attackerHasWritableMapping,
                   hashedContents, loaderReads>>

HashCopy ==
    /\ CurrentStep = "hash"
    /\ hashedContents' = copyContents
    /\ Advance
    /\ UNCHANGED <<storedContents, copyContents, copyWriteSealed,
                   copyFutureWriteSealed, attackerHasWritableMapping,
                   loaderReads, engineRefused>>

CheckDigest ==
    /\ CurrentStep = "check"
    /\ IF hashedContents = Signed
       THEN Advance /\ UNCHANGED engineRefused
       ELSE engineRefused' = TRUE /\ UNCHANGED engineStep
    /\ UNCHANGED <<storedContents, copyContents, copyWriteSealed,
                   copyFutureWriteSealed, attackerHasWritableMapping,
                   hashedContents, loaderReads>>

LoaderReadsCopy ==
    /\ CurrentStep = "load"
    /\ loaderReads' = Append(loaderReads, copyContents)
    /\ Advance
    /\ UNCHANGED <<storedContents, copyContents, copyWriteSealed,
                   copyFutureWriteSealed, attackerHasWritableMapping,
                   hashedContents, engineRefused>>

EngineActs ==
    /\ EngineRunning
    /\ \/ CreateCopy
       \/ CopyStoredFile
       \/ CopyAndHashTogether
       \/ SealCopy
       \/ HashCopy
       \/ CheckDigest
       \/ LoaderReadsCopy

CopyIsWritable ==
    /\ copyContents /= Missing
    /\ ~copyWriteSealed
    /\ ~copyFutureWriteSealed

AttackerRewritesStoredFile ==
    /\ storedContents' = Tampered
    /\ UNCHANGED <<copyContents, copyWriteSealed, copyFutureWriteSealed,
                   attackerHasWritableMapping, hashedContents, loaderReads,
                   engineStep, engineRefused>>

AttackerWritesCopyThroughProc ==
    /\ CopyIsWritable
    /\ copyContents' = Tampered
    /\ UNCHANGED <<storedContents, copyWriteSealed, copyFutureWriteSealed,
                   attackerHasWritableMapping, hashedContents, loaderReads,
                   engineStep, engineRefused>>

AttackerMapsCopyWritable ==
    /\ CopyIsWritable
    /\ ~attackerHasWritableMapping
    /\ attackerHasWritableMapping' = TRUE
    /\ UNCHANGED <<storedContents, copyContents, copyWriteSealed,
                   copyFutureWriteSealed, hashedContents, loaderReads,
                   engineStep, engineRefused>>

AttackerWritesThroughMapping ==
    /\ attackerHasWritableMapping
    /\ copyContents' = Tampered
    /\ UNCHANGED <<storedContents, copyWriteSealed, copyFutureWriteSealed,
                   attackerHasWritableMapping, hashedContents, loaderReads,
                   engineStep, engineRefused>>

AttackerUnmapsCopy ==
    /\ attackerHasWritableMapping
    /\ attackerHasWritableMapping' = FALSE
    /\ UNCHANGED <<storedContents, copyContents, copyWriteSealed,
                   copyFutureWriteSealed, hashedContents, loaderReads,
                   engineStep, engineRefused>>

AttackerActs ==
    \/ AttackerRewritesStoredFile
    \/ AttackerWritesCopyThroughProc
    \/ AttackerMapsCopyWritable
    \/ AttackerWritesThroughMapping
    \/ AttackerUnmapsCopy

Next == EngineActs \/ AttackerActs

Spec == Init /\ [][Next]_vars

=============================================================================
