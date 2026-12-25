// The vendor's base policies (specs/0014, ACC-17): the permission table of
// the spec's Design, and the forbids no site policy can remove. Every
// policy carries an id so a refusal names the rule that decided it.

// A person who holds every role, as a personal site's owner and an
// enterprise site's first administrator do, may do everything, actions
// added later included (specs/0165, OWN-1).
@id("every-role-everything")
permit(principal is Person, action, resource)
when {
    principal in Role::"Observer" && principal in Role::"Operator" &&
    principal in Role::"Engineer" && principal in Role::"Supervisor" &&
    principal in Role::"ConfigureAdmin" && principal in Role::"SecurityAdmin"
};

// Observer: look, never touch.
@id("observer-task")
permit(principal in Role::"Observer", action == Action::"ReadExplanation", resource is Task);
@id("observer-engine")
permit(principal in Role::"Observer", action == Action::"ReadDecisionRecords", resource is Engine);

// Operator: the person who decides.
@id("operator-task")
permit(principal in Role::"Operator", action in [Action::"ReadExplanation", Action::"ActOnDecision"], resource is Task);

// Supervisor: an operator who can also take a model out of service.
@id("supervisor-task")
permit(principal in Role::"Supervisor", action in [Action::"ReadExplanation", Action::"ActOnDecision"], resource is Task);
@id("supervisor-engine")
permit(principal in Role::"Supervisor", action in [Action::"ReadDecisionRecords", Action::"RollBackModel"], resource is Engine);

// Engineer: models, thresholds and training.
@id("engineer-task")
permit(principal in Role::"Engineer", action in [Action::"ReadExplanation", Action::"ChangeThreshold"], resource is Task);
@id("engineer-engine")
permit(principal in Role::"Engineer", action in [Action::"LoadModel", Action::"ReadDecisionRecords", Action::"ExportTrainingData", Action::"ImportBundle", Action::"PromoteModel", Action::"RollBackModel", Action::"StartTraining"], resource is Engine);

// ConfigureAdmin: every setting that is not about security.
@id("configure-admin-task")
permit(principal in Role::"ConfigureAdmin", action == Action::"ChangeThreshold", resource is Task);
@id("configure-admin-engine")
permit(principal in Role::"ConfigureAdmin", action in [Action::"LoadModel", Action::"ReadDecisionRecords", Action::"ImportBundle", Action::"PromoteModel", Action::"RollBackModel", Action::"ShredRecords", Action::"ChangeSettings", Action::"ManageConnections"], resource is Engine);

// SecurityAdmin: accounts, roles, rules, sessions and the security log.
@id("security-admin-engine")
permit(principal in Role::"SecurityAdmin", action in [Action::"ExportSecurityLog", Action::"ManagePrincipals", Action::"ManageRoles", Action::"ChangePolicy"], resource is Engine);
@id("security-admin-sessions")
permit(principal in Role::"SecurityAdmin", action == Action::"EndSession", resource);

// Asking a decision model, for the roles that may chat with a model
// (specs/0165, OWN-2).
@id("person-decide")
permit(principal is Person, action == Action::"Decide", resource is Task)
when { principal in [Role::"Operator", Role::"Supervisor", Role::"Engineer", Role::"ConfigureAdmin"] };

// Programs, by purpose.
@id("product-program-engine")
permit(principal is Program, action in [Action::"LoadModel", Action::"ShredRecords"], resource is Engine)
when { principal.purpose == "product" };
@id("product-program-task")
permit(principal is Program, action in [Action::"Decide", Action::"ReadExplanation"], resource is Task)
when { principal.purpose == "product" };
@id("training-program-engine")
permit(principal is Program, action in [Action::"ExportTrainingData", Action::"ImportBundle", Action::"PromoteModel", Action::"StartTraining"], resource is Engine)
when { principal.purpose == "training" };
@id("audit-program-engine")
permit(principal is Program, action in [Action::"ReadDecisionRecords", Action::"ExportSecurityLog"], resource is Engine)
when { principal.purpose == "audit" };

// Models served to people and programs (specs/0015, SRV-22).
@id("operator-chat")
permit(principal in Role::"Operator", action == Action::"Chat", resource is Model);
@id("supervisor-chat")
permit(principal in Role::"Supervisor", action == Action::"Chat", resource is Model);
@id("engineer-chat")
permit(principal in Role::"Engineer", action == Action::"Chat", resource is Model);
@id("configure-admin-chat")
permit(principal in Role::"ConfigureAdmin", action == Action::"Chat", resource is Model);
@id("product-program-chat")
permit(principal is Program, action == Action::"Chat", resource is Model)
when { principal.purpose == "product" };
// Embeddings on served models (specs/0023, VEN-21): the same principals as
// chat, as an action of its own so a site can allow one without the other.
@id("operator-embed")
permit(principal in Role::"Operator", action == Action::"Embed", resource is Model);
@id("supervisor-embed")
permit(principal in Role::"Supervisor", action == Action::"Embed", resource is Model);
@id("engineer-embed")
permit(principal in Role::"Engineer", action == Action::"Embed", resource is Model);
@id("configure-admin-embed")
permit(principal in Role::"ConfigureAdmin", action == Action::"Embed", resource is Model);
@id("product-program-embed")
permit(principal is Program, action == Action::"Embed", resource is Model)
when { principal.purpose == "product" };
@id("read-models-everyone")
permit(principal, action == Action::"ReadModels", resource is Engine);
@id("engineer-unload-model")
permit(principal in Role::"Engineer", action == Action::"UnloadModel", resource is Engine);
@id("configure-admin-unload-model")
permit(principal in Role::"ConfigureAdmin", action == Action::"UnloadModel", resource is Engine);
@id("product-program-unload-model")
permit(principal is Program, action == Action::"UnloadModel", resource is Engine)
when { principal.purpose == "product" };
@id("security-admin-bindings")
permit(principal in Role::"SecurityAdmin", action == Action::"ManageBindings", resource is Engine);

// Connections (specs/0170, CNX-14): only those a connection names, whatever
// their roles are.
@id("person-named-for-connection")
permit(principal is Person, action == Action::"UseConnection", resource is Connection)
when { resource.everyone || resource.people.contains(principal) };
@id("program-named-for-connection")
permit(principal is Program, action == Action::"UseConnection", resource is Connection)
when { resource.everyone || resource.programs.contains(principal) };

// Changes to what is connected (specs/0177, CHG-18): a person decides, who
// may use the connection. The engine asks besides that it is the person
// whose answer prepared the change.
@id("person-named-for-connection-changes")
permit(principal is Person, action == Action::"ApproveChange", resource is Connection)
when { resource.everyone || resource.people.contains(principal) };

// Every principal on itself.
@id("person-own-session")
permit(principal is Person, action == Action::"EndSession", resource is Person)
when { principal == resource };
@id("program-own-session")
permit(principal is Program, action == Action::"EndSession", resource is Program)
when { principal == resource };
@id("person-own-password")
permit(principal is Person, action == Action::"ChangePassword", resource is Person)
when { principal == resource };

// Forbids: these win over any permit a site adds.
@id("forbid-person-not-named-for-connection")
forbid(principal is Person, action == Action::"UseConnection", resource is Connection)
unless { resource.everyone || resource.people.contains(principal) };
@id("forbid-program-not-named-for-connection")
forbid(principal is Program, action == Action::"UseConnection", resource is Connection)
unless { resource.everyone || resource.programs.contains(principal) };
@id("forbid-person-not-named-changing-connection")
forbid(principal is Person, action == Action::"ApproveChange", resource)
unless { resource is Connection && (resource.everyone || resource.people.contains(principal)) };
@id("forbid-program-approving-changes")
forbid(principal is Program, action == Action::"ApproveChange", resource);
@id("forbid-program-acting-on-decisions")
forbid(principal is Program, action == Action::"ActOnDecision", resource);
@id("forbid-security-actions-outside-security-admin")
forbid(principal, action in [Action::"ManagePrincipals", Action::"ManageRoles", Action::"ChangePolicy", Action::"ManageBindings"], resource)
unless { principal in Role::"SecurityAdmin" };
@id("forbid-security-log-export-outside-security-admin-and-audit")
forbid(principal, action == Action::"ExportSecurityLog", resource)
unless { principal in Role::"SecurityAdmin" || (principal is Program && principal.purpose == "audit") };
@id("forbid-person-ending-another-person-session")
forbid(principal is Person, action == Action::"EndSession", resource is Person)
when { principal != resource } unless { principal in Role::"SecurityAdmin" };
@id("forbid-person-ending-program-session")
forbid(principal is Person, action == Action::"EndSession", resource is Program)
unless { principal in Role::"SecurityAdmin" };
@id("forbid-program-ending-person-session")
forbid(principal is Program, action == Action::"EndSession", resource is Person)
unless { principal in Role::"SecurityAdmin" };
@id("forbid-program-ending-another-program-session")
forbid(principal is Program, action == Action::"EndSession", resource is Program)
when { principal != resource } unless { principal in Role::"SecurityAdmin" };
@id("forbid-password-change-of-another")
forbid(principal, action == Action::"ChangePassword", resource)
unless { principal == resource };
