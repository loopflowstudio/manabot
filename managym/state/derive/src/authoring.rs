//! `#[derive(Authoring)]`: the strict JSON mapping of a card-definition type.
//!
//! Container: `#[author(tag = "..")]`, `#[author(default)]` (omit a field of
//! this type holding its `Default`). Field: `flatten`, `default = ..`,
//! `runtime` (never authored). Variant: `rename = ".."`, `integer` (a bare
//! number), `bare` (a bare array), `runtime`.

use proc_macro2::TokenStream as Tokens;
use quote::{format_ident, quote};
use syn::{Data, DeriveInput, Fields, Index};

use crate::{attrs, author_attrs, snake_case};

struct Body {
    writes: Vec<Tokens>,
    reads: Vec<Tokens>,
    binds: Vec<Tokens>,
    keys: Vec<String>,
    flat: Vec<syn::Type>,
}

/// The fields of one struct or variant, writing into `out` and reading from
/// `fields`.
fn named(fields: &Fields) -> syn::Result<Body> {
    let mut body = Body {
        writes: Vec::new(),
        reads: Vec::new(),
        binds: Vec::new(),
        keys: Vec::new(),
        flat: Vec::new(),
    };
    for (index, field) in fields.iter().enumerate() {
        let attrs = author_attrs(&field.attrs)?;
        let ident = field.ident.as_ref().expect("named field");
        let bind = format_ident!("f{}", index);
        let ty = &field.ty;
        if attrs.runtime {
            body.reads
                .push(quote!(#ident: ::core::default::Default::default()));
            continue;
        }
        body.binds.push(quote!(#ident: #bind));
        if attrs.flatten {
            body.writes
                .push(quote!(Authoring::write_fields(#bind, out);));
            body.reads
                .push(quote!(#ident: <#ty as Authoring>::take_fields(fields, at)?));
            body.flat.push(ty.clone());
            continue;
        }
        let name = attrs
            .rename
            .unwrap_or_else(|| ident.to_string().trim_start_matches("r#").to_string());
        match attrs.default {
            Some(default) => {
                body.writes.push(quote! {
                    if *#bind != #default {
                        out.push((#name.to_string(), Authoring::to_json(#bind)));
                    }
                });
                body.reads
                    .push(quote!(#ident: fields.take_or(#name, at, #default)?));
            }
            None => {
                body.writes.push(quote!(put(out, #name, #bind);));
                body.reads.push(quote!(#ident: fields.take(#name, at)?));
            }
        }
        body.keys.push(name);
    }
    Ok(body)
}

fn is_option(ty: &syn::Type) -> bool {
    matches!(ty, syn::Type::Path(path)
        if path.path.segments.last().is_some_and(|segment| segment.ident == "Option"))
}

pub fn expand(input: &DeriveInput) -> syn::Result<Tokens> {
    let name = &input.ident;
    let owner = name.to_string();
    let mut generics = input.generics.clone();
    for param in generics.type_params_mut() {
        param
            .bounds
            .push(syn::parse_quote!(::managym_state::authoring::Authoring));
        param.bounds.push(syn::parse_quote!(::core::cmp::PartialEq));
    }
    let (impl_generics, _, _) = generics.split_for_impl();
    let (_, ty_generics, where_clause) = input.generics.split_for_impl();
    let container = author_attrs(&input.attrs)?;
    let defaults = container.default_type.then(|| {
        quote! {
            fn absent() -> ::core::option::Option<Self> {
                ::core::option::Option::Some(::core::default::Default::default())
            }

            fn is_author_default(&self) -> bool {
                *self == <Self as ::core::default::Default>::default()
            }
        }
    });
    let mut checks = Vec::new();

    let items = match &input.data {
        Data::Struct(data) => match &data.fields {
            Fields::Named(_) => {
                let Body {
                    writes,
                    reads,
                    binds,
                    keys,
                    flat,
                } = named(&data.fields)?;
                for ty in &flat {
                    checks.push(quote! {
                        assert!(
                            Keys { own: &[#(#keys),*], flat: &[] }.disjoint(&<#ty as Authoring>::KEYS),
                            concat!("a field of ", #owner, " shares its name with a flattened one")
                        );
                    });
                }
                quote! {
                    const MERGES: bool = true;
                    const KEYS: Keys = Keys {
                        own: &[#(#keys),*],
                        flat: &[#(&<#flat as Authoring>::KEYS),*],
                    };

                    fn to_json(&self) -> Json {
                        let mut out = Object::new();
                        self.write_fields(&mut out);
                        Json::Object(out)
                    }

                    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
                        let mut fields = Fields::new(value, at)?;
                        let out = Self::take_fields(&mut fields, at)?;
                        fields.finish(at)?;
                        Ok(out)
                    }

                    fn write_fields(&self, out: &mut Object) {
                        let Self { #(#binds,)* .. } = self;
                        #(#writes)*
                    }

                    fn take_fields(fields: &mut Fields, at: &mut Path) -> Result<Self, AuthoringError> {
                        Ok(Self { #(#reads),* })
                    }
                }
            }
            Fields::Unnamed(unnamed) if unnamed.unnamed.len() == 1 => {
                let ty = &unnamed.unnamed[0].ty;
                quote! {
                    fn to_json(&self) -> Json {
                        Authoring::to_json(&self.0)
                    }

                    fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
                        <#ty as Authoring>::from_json(value, at).map(Self)
                    }
                }
            }
            _ => {
                return Err(syn::Error::new(
                    input.ident.span(),
                    "Authoring needs named fields or a newtype",
                ))
            }
        },
        Data::Enum(data) => {
            let tag = container.tag;
            let rule = attrs(&input.attrs)?.rename_all;
            let mut writes = Vec::new();
            // `"Variant"`
            let mut units = Vec::new();
            // `{"tag": "Variant", ..}`
            let mut tagged = Vec::new();
            // `{"Variant": payload}`
            let mut keyed = Vec::new();
            let mut integer = None;
            let mut bare = None;
            for variant in &data.variants {
                let attrs = author_attrs(&variant.attrs)?;
                let ident = &variant.ident;
                if attrs.runtime {
                    writes.push(quote!(Self::#ident { .. } => ::core::unreachable!(
                        "a card definition never holds this variant"
                    )));
                    continue;
                }
                let vname = attrs.rename.unwrap_or_else(|| match rule.as_deref() {
                    Some("snake_case") => snake_case(&ident.to_string()),
                    _ => ident.to_string(),
                });
                match &variant.fields {
                    Fields::Unit => {
                        writes.push(quote!(Self::#ident => Json::str(#vname)));
                        units.push(quote!(#vname => Ok(Self::#ident),));
                    }
                    Fields::Named(_) => {
                        let Body {
                            writes: body,
                            reads,
                            binds,
                            keys,
                            flat,
                        } = named(&variant.fields)?;
                        if let Some(tag) = &tag {
                            checks.push(quote! {
                                assert!(
                                    !Keys {
                                        own: &[#(#keys),*],
                                        flat: &[#(&<#flat as Authoring>::KEYS),*],
                                    }
                                    .contains(#tag),
                                    concat!("a field of ", #owner, "::", #vname, " shares its name with the tag")
                                );
                            });
                            writes.push(quote! {
                                Self::#ident { #(#binds,)* .. } => {
                                    let mut object = vec![(#tag.to_string(), Json::str(#vname))];
                                    let out = &mut object;
                                    #(#body)*
                                    Json::Object(object)
                                }
                            });
                            tagged.push(quote!(#vname => Self::#ident { #(#reads),* },));
                        } else {
                            writes.push(quote! {
                                Self::#ident { #(#binds,)* .. } => {
                                    let mut object = Object::new();
                                    let out = &mut object;
                                    #(#body)*
                                    variant(#vname, Json::Object(object))
                                }
                            });
                            keyed.push(quote! {
                                #vname => at.field(#vname, |at| {
                                    let mut object = Fields::new(payload, at)?;
                                    let fields = &mut object;
                                    let out = Self::#ident { #(#reads),* };
                                    object.finish(at)?;
                                    Ok(out)
                                }),
                            });
                        }
                    }
                    Fields::Unnamed(unnamed) if unnamed.unnamed.len() == 1 => {
                        let ty = &unnamed.unnamed[0].ty;
                        // `Variant(None)` is the bare name; JSON has no null here.
                        if is_option(ty) {
                            writes.push(quote!(Self::#ident(None) => Json::str(#vname)));
                            units.push(quote!(#vname => Ok(Self::#ident(None)),));
                        }
                        if attrs.integer {
                            integer = Some(quote! {
                                Json::Int(n) => <#ty as Authoring>::from_json(Json::Int(n), at)
                                    .map(Self::#ident),
                            });
                            writes.push(quote!(Self::#ident(f0) => Authoring::to_json(f0)));
                        } else if attrs.bare {
                            bare = Some(quote! {
                                items @ Json::Array(_) => <#ty as Authoring>::from_json(items, at)
                                    .map(Self::#ident),
                            });
                            writes.push(quote!(Self::#ident(f0) => Authoring::to_json(f0)));
                        } else if let Some(tag) = &tag {
                            checks.push(quote! {
                                assert!(
                                    !<#ty as Authoring>::KEYS.contains(#tag),
                                    concat!("a payload field of ", #owner, "::", #vname, " shares its name with the tag")
                                );
                            });
                            writes.push(quote! {
                                Self::#ident(f0) => if <#ty as Authoring>::MERGES {
                                    let mut object = vec![(#tag.to_string(), Json::str(#vname))];
                                    Authoring::write_fields(f0, &mut object);
                                    Json::Object(object)
                                } else {
                                    variant(#vname, Authoring::to_json(f0))
                                }
                            });
                            tagged.push(quote! {
                                #vname if <#ty as Authoring>::MERGES => {
                                    Self::#ident(<#ty as Authoring>::take_fields(fields, at)?)
                                }
                            });
                            keyed.push(quote! {
                                #vname if !<#ty as Authoring>::MERGES => at.field(#vname, |at| {
                                    <#ty as Authoring>::from_json(payload, at).map(Self::#ident)
                                }),
                            });
                        } else {
                            writes.push(quote! {
                                Self::#ident(f0) => variant(#vname, Authoring::to_json(f0))
                            });
                            keyed.push(quote! {
                                #vname => at.field(#vname, |at| {
                                    <#ty as Authoring>::from_json(payload, at).map(Self::#ident)
                                }),
                            });
                        }
                    }
                    Fields::Unnamed(unnamed) => {
                        let count = unnamed.unnamed.len();
                        let binds: Vec<_> = (0..count).map(|i| format_ident!("f{}", i)).collect();
                        let reads = unnamed.unnamed.iter().enumerate().map(|(i, field)| {
                            let ty = &field.ty;
                            let i = Index::from(i);
                            quote! {
                                at.index(#i, |at| {
                                    <#ty as Authoring>::from_json(items.next().expect("counted"), at)
                                })?
                            }
                        });
                        writes.push(quote! {
                            Self::#ident(#(#binds),*) => variant(
                                #vname,
                                Json::Array(vec![#(Authoring::to_json(#binds)),*]),
                            )
                        });
                        keyed.push(quote! {
                            #vname => at.field(#vname, |at| {
                                let mut items = elements(payload, #count, at)?.into_iter();
                                Ok(Self::#ident(#(#reads),*))
                            }),
                        });
                    }
                }
            }
            let unknown = quote! {
                other => Err(at.error(format!(
                    "unknown or misshapen {} variant \"{other}\"", #owner
                )))
            };
            let by_tag = tag.as_ref().map(|tag| {
                quote! {
                    Json::Object(entries) if entries.iter().any(|(key, _)| key == #tag) => {
                        let mut object = Fields::new(Json::Object(entries), at)?;
                        let fields = &mut object;
                        let name: String = fields.take(#tag, at)?;
                        let out = match name.as_str() {
                            #(#tagged)*
                            #unknown?,
                        };
                        object.finish(at)?;
                        Ok(out)
                    }
                }
            });
            quote! {
                fn to_json(&self) -> Json {
                    match self { #(#writes),* }
                }

                #[allow(unused_variables)]
                fn from_json(value: Json, at: &mut Path) -> Result<Self, AuthoringError> {
                    match value {
                        #integer
                        #bare
                        Json::Str(name) => match name.as_str() {
                            #(#units)*
                            #unknown,
                        },
                        #by_tag
                        other => {
                            let (name, payload) = entry(other, at)?;
                            match name.as_str() {
                                #(#keyed)*
                                #unknown,
                            }
                        }
                    }
                }
            }
        }
        Data::Union(_) => {
            return Err(syn::Error::new(
                input.ident.span(),
                "Authoring does not support unions",
            ))
        }
    };

    // Names are checked where the type is concrete, so a collision fails the
    // build rather than a card.
    let checks = (input.generics.params.is_empty()).then(|| quote!(const _: () = { #(#checks)* };));

    Ok(quote! {
        #[cfg(feature = "authoring")]
        const _: () = {
            #[allow(unused_imports)]
            use ::managym_state::authoring::{
                elements, entry, put, variant, Authoring, AuthoringError, Fields, Json, Keys,
                Object, Path,
            };

            impl #impl_generics Authoring for #name #ty_generics #where_clause {
                #items
                #defaults
            }

            #checks
        };
    })
}
